"""Use measured disparity as response, not as the noisy regressor."""
from geometry import *
from experiment import load,estimate,metrics,run
from supplement import extend
def fit_inverse(D,V,B,d,group):
    # f(s) is disparity inferred by projecting flow on the scaled body plus the lever.
    # Returns c=(1+s)*offset for compatibility with the first estimator.
    V2=np.maximum(1.e-10,np.sum(V*V,1))
    par=np.sum(D*V,1)/V2
    perp=np.linalg.norm(D-par[:,None]*V,axis=1)
    w0=1./(.3**2+.6**2/V2)/(1+(perp/2.)**2)
    s=b=0.
    prior=np.diag([.2**-2,2.**-2])
    for width in (10.,5.,3.,2.,2.,2.):
        W=V+B*s
        den=np.maximum(1.e-10,np.sum(W*W,1))
        z=np.sum(D*W,1)/den
        dz=np.sum((D-2*z[:,None]*W)*B,1)/den
        J=np.column_stack([-dz,np.ones(len(d))])
        y=z-d-s*dz
        w=w0/(1+((d+b-z)/width)**2/(.3**2+.6**2/V2))
        H=np.einsum('ij,ik,i->ijk',J,J,w)
        g=J*(w*y)[:,None]
        A=H.sum(0);rhs=g.sum(0)
        P=np.linalg.inv(A+prior)
        s,b=np.einsum('ij,j->i',P,rhs)
        s=np.clip(s,-.5,.5)
    ds=[]
    for j in range(4):
        ok=group==j
        if sum(ok&(w/w0>.25)&(perp<3))<4:continue
        ds.append(np.linalg.solve(A+prior-H[ok].sum(0),rhs-g[ok].sum(0)))
    sd=np.sqrt(np.diag(P))
    if len(ds)>1:sd=np.hypot(sd,np.std(ds,axis=0)*np.sqrt(len(ds)-1))
    else:sd=np.maximum(sd,[.2,2.])
    return np.r_[s,(1+s)*b,sd[0],sd[1]*(1+s),rhs[0]/(A[0,0]+prior[0,0]),A[0,1]/max(A[0,0],1.e-10),len(ds),sum((w/w0>.25)&(perp<3))]
def process(n):
    a,g,t,z=load(n);o=dict(np.load('inputs/'+n+'-obs.npz'))
    groups=np.split(o['rows'],o['cut'][:-1])
    rng=np.random.default_rng(349)
    L=np.linalg.norm(np.diff(a['poses'][::2,1:4],axis=0),axis=1)
    inv=np.full_like(g,np.nan);rows=[]
    for j in range(len(g)):
        r=groups[j];r=r[(r[:,6]>0.)&np.isfinite(r).all(1)].astype(float)
        U,V,y=project(a['poses'][2*j:2*j+3],r,o['K'],o['T'],FB[n])
        group=2*np.minimum(r[:,0],r[:,1])+(r[:,0]>r[:,1])
        d=r[:,6]*FB[n];B=U/d[:,None];D=y+d[:,None]*V
        ok=(np.linalg.norm(D,axis=1)>6)&(np.sum(V*V,axis=1)>1.e-6)
        if ok.sum()>=20:inv[j]=fit_inverse(D[ok],V[ok],B[ok],d[ok],group[ok])
        if L[j]<.05 or not np.isfinite(g[j,0]) or abs(g[j,0])>=.30 or abs(g[j,1])>=4 or g[j,6]<3 or g[j,7]<20:continue
        # Identical samples, perturbations and original selection to stress.py.
        mask=np.linalg.norm(U,axis=1)>6
        D,V,B,d,group=[x[mask] for x in (D,V,B,d,group)]
        base=fit_inverse(D,V,B,d,group)
        err=rng.normal(size=len(d));err=(err-err.mean())/err.std()
        for kind,e,q in [('combined',-.05,.5),('white',0.,.5*err),('short',-.05,0.),('depth+',0.,.5)]:
            v=fit_inverse(D,V+B*e,B*(1+e),d+q,group)
            rows.append(dict(route=n,packet=j,kind=kind,scale=(1+v[0])/(1+base[0])-1,
                beta=v[1]/(1+v[0])-base[1]/(1+base[0]),expected=1/(1+e)-1,px=-np.mean(q)))
    np.save('stats/'+n+'-inverse.npy',inv)
    ref=dict(np.load('data/'+n+'-eval.npz'))
    y=estimate(a,inv,t)
    metrics_out=[]
    for name,i in [('direct',0),('bound',2),('pixel',5)]:
        target=extend(a['s'],y[:,i])
        p=run(a,t,target,np.ones((len(g),4)))
        metrics_out.append(metrics(n,name,ref,p))
        np.savez_compressed('paths/'+n+'-inv-'+name+'.npz',p=p,target=target)
    print(n,len(rows),np.round([m['pct'] for m in metrics_out],3),flush=True)
    return rows,metrics_out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        a,b=zip(*pool.map(process,ROUTES))
    save('inverse-stress.csv',sum(a,[]));save('inverse.csv',sum(b,[]))
