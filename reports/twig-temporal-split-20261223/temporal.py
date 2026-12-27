"""Forward filtering of source disparity and 2D KLT drift, without reference poses."""
from experiment import *
def geometry(a):
    s=a['s'];t=a['t'];K=a['K'];T=a['T']
    rot=integrate(a['time'],a['stamps'],a['rates'])*Rotation.from_matrix(T[:3,:3])
    f=np.diag(K)[:2];pp=K[:2,2]
    ray=np.c_[(a['src']-pp)/f,np.ones(len(s))]
    x=(rot[t].inv()*rot[s]).apply(ray)
    b=x[:,:2]/np.maximum(.05,x[:,2:])*f+pp
    p=a['depth'][:,:2];h=p-b
    d=a['rho']*float(a['fxB'])
    ok=(norm(h)>=1)&(x[:,2]>.05)&(d>0)&(a['age']<=9)
    u=np.where(ok[:,None],h/np.maximum(norm(h)[:,None],1e-10),0.)
    # p(d) = f*(x_xy + v_xy*d/fB)/(x_z+v_z*d/fB) + pp
    J=np.where(ok[:,None],h*x[:,2:]/(np.maximum(.01,d)*a['depth'][:,5])[:,None],0.)
    return ok,u,J,np.where(ok[:,None],a['target']-p,0.)

def track_filter(a,q,mode='split',geo=None):
    """Output at row t uses data only through t-1; posterior values for depth checks."""
    ok,u,J,gap=geometry(a) if geo is None else geo
    ids=a['id'];age=a['age'];N=len(a['points']);M=len(ids)
    U=np.zeros((N,3));P=np.zeros((N,3,3))
    if mode!='drift':P[:,0,0]=.5**2
    total=np.zeros(N,int)
    out=np.zeros((M,6))
    # Row t stores predicted drift (x,y), predicted disparity correction,
    # posterior disparity correction and variance, number of previous supports.
    for k in range(1,10):
        rows=np.flatnonzero((age==k)&(a['rho']>0))
        ix=ids[rows]
        if mode=='last':
            P[ix]=0;P[ix,0,0]=.25;U[ix]=0
        elif mode=='white':
            U[ix,1:]=0;P[ix,1:,:]=0;P[ix,:,1:]=0
        step=q*q*(k if mode in ('last','white') else 1)
        P[ix,1,1]+=step;P[ix,2,2]+=step
        out[rows,:3]=U[ix][:,[1,2,0]]
        out[rows,5]=total[ix]
        sel=rows[ok[rows]];i=ids[sel]
        total[i]+=1
        H=np.empty((len(i),2,3));H[:,:,0]=J[sel];H[:,:,1:]=np.eye(2)
        noise=q*q+a['depth'][sel,2]**2*a['depth'][sel,3]
        PH=np.einsum('nij,nkj->nik',P[i],H)
        S=np.einsum('nij,njk->nik',H,PH)+noise[:,None,None]*np.eye(2)
        K=np.einsum('nij,njk->nik',PH,np.linalg.inv(S))
        e=gap[sel]-np.einsum('nij,nj->ni',H,U[i])
        U[i]+=np.einsum('nij,nj->ni',K,e)
        P[i]-=np.einsum('nij,nkj->nik',K,PH)
        out[rows,3]=U[ix,0];out[rows,4]=P[ix,0,0]
    return out

def signals(a):
    q=float((ROOT/'first/scale.txt').read_text())
    geo=geometry(a)
    ok,u,J,gap=geo
    cross,normal,valid=prior(a)
    axis=normal[:,::-1]*[-1,1]
    result={}
    for mode in ('split','drift','white','last'):
        state=track_filter(a,q,mode,geo)
        correction=axis*dot(axis,state[:,:2])[:,None]*valid[:,None]
        result[mode]=(state,correction)
    # Alternative using previous raw displacement without the depth decomposition.
    prev=np.full((len(a['points']),32),-1,int)
    prev[a['id'],a['age']]=np.arange(len(ok))
    back=prev[a['id'],a['age']-1]
    raw=axis*dot(u[back],gap[back])[:,None]*valid[:,None]
    return geo,result,raw,cross[:,None]*normal,valid
