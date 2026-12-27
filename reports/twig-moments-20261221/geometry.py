"""One scale and one additive disparity residual per packet. Do not use any GT."""
from replay import *
from scipy.spatial.transform import Rotation
FB=dict(zip(ROUTES,[63.45581447888104]*3+[63.49531020162751,29.44903153350192,29.44903153350192,41.4640317848221]))
def project(packet,rows,K,Tbc,fb):
    # Pos(t) is a body position; scaling must not change the lever arm.
    r=Rotation.from_quat(packet[:,4:])
    cameras=np.einsum('ijk,kl->ijl',r.as_matrix(),Tbc[:3,:3])
    arm=r.apply(Tbc[:3,3])
    pos=packet[:,1:4]
    i,j=rows[:,0].astype(int),rows[:,1].astype(int)
    f,c=K.diagonal()[:2],K[:2,2]
    rays=np.column_stack([(rows[:,2:4]-c)/f,np.ones(len(rows))])
    src=np.einsum('nij,nj->ni',cameras[i],rays)
    target=(rows[:,4:6]-c)/f
    def plane(x):
        z=np.einsum('nji,nj->ni',cameras[j],x)
        return (z[:,:2]-target*z[:,2:])*f
    A=plane(pos[i]-pos[j]);armQ=plane(arm[i]-arm[j])
    U=A*rows[:,6,None];V=(A+armQ)/fb
    y=-plane(src)-V*(rows[:,6,None]*fb)
    return U,V,y

def fit(U,V,y,group,delta_sd=2.):
    # Solve local 2D motion residual = U*s + V*c. c approximates (1+s)*delta.
    # An offset of two px and a fractional error of .20 define broad priors.
    J=np.stack((U,V),axis=2)
    p=np.zeros(2)
    # About 0.6 px flow and 0.3 px disparity, as in stereo_fit.
    beta=.3**2/(.6**2+.3**2*np.sum(V*V,axis=1))
    wJ=(J-np.einsum('ij,ik,i->ijk',V,np.einsum('ij,ijk->ik',V,J),beta))/.6**2
    H=np.einsum('ijk,ijl->ikl',wJ,J)
    g=np.einsum('ijk,ij->ik',wJ,y)
    prior=np.diag([.2**-2,delta_sd**-2])
    for width in (10.,5.,3.,2.,2.,2.):
        d=y-np.einsum('ijk,k->ij',J,p)
        q=(np.sum(d*d,1)-beta*np.sum(d*V,1)**2)/.6**2
        w=1/(1+q/width**2)
        A=np.einsum('ijk,i->jk',H,w)
        rhs=np.einsum('ik,i->k',g,w)
        P=np.linalg.inv(A+prior)
        p=np.einsum('ij,j->i',P,rhs)
    # Grouped delete-one-direction estimates. Measures sensitivity to directional support.
    ds=[]
    for j in range(4):
        ok=group==j
        if sum(ok&(w>.25))<4:continue
        X=A+prior-np.einsum('ijk,i->jk',H[ok],w[ok])
        b=rhs-np.einsum('ik,i->k',g[ok],w[ok])
        ds.append(np.linalg.solve(X,b))
    sd=np.sqrt(np.diag(P))
    if len(ds)>1:sd=np.hypot(sd,np.std(ds,axis=0)*np.sqrt(len(ds)-1))
    else:sd=np.maximum(sd,[.2,2.])
    # Estimate local scale around fixed depth and geometric sensitivity.
    return np.r_[p,sd,rhs[0]/(A[0,0]+prior[0,0]),A[0,1]/max(A[0,0],1.e-10),len(ds),sum(w>.25)]
def packet_features(packet,rows,K,Tbc,fb):
    rows=rows[(rows[:,6]>0.)&np.isfinite(rows).all(1)].astype(float)
    if len(rows)<20:return np.full(8,np.nan)
    U,V,y=project(packet,rows,K,Tbc,fb)
    group=2*np.minimum(rows[:,0],rows[:,1])+(rows[:,0]>rows[:,1])
    ok=np.linalg.norm(U,axis=1)>6
    if sum(ok)<20:return np.full(8,np.nan)
    return fit(U[ok],V[ok],y[ok],group[ok])
def calculate(n,limit=None):
    a=np.load('data/'+n+'.npz');o=dict(np.load('inputs/'+n+'-obs.npz'))
    poses=a['poses'];K=o['K'];T=o['T']
    N=(len(poses)-1)//2 if limit is None else limit
    np.testing.assert_allclose(poses[:2*N+1,0],o['t'][:2*N+1],atol=1.e-6,rtol=0.)
    groups=np.split(o['rows'],o['cut'][:-1])
    return np.array([packet_features(poses[2*j:2*j+3],groups[j],K,T,FB[n]) for j in range(N)])
def build(n):
    stats=calculate(n)
    np.save('stats/'+n+'.npy',stats)
    ok=np.isfinite(stats[:,0])
    print(n,len(stats),ok.sum(),np.round(np.nanmedian(stats,axis=0),4),np.round(np.nanpercentile(stats[:,0],[10,90]),4),flush=True)
if __name__=='__main__':
    Path('stats').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(build,ROUTES))
