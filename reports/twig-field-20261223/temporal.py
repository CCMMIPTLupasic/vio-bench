"""Fixed gyro, one disparity per ID, all long links retained. Conditional innovation uses the preceding observed ray."""
from spatial import *
def operators(i,j,ix,x,y,g,f,B,ids,alpha,repeat,sigma=.5,transport=True,axis=None):
    n=len(g);ne=len(i);N=len(ids)
    C=g[j].inv().as_matrix()[ix]
    E=(C[:,:2]-C[:,2:]*y[:,:2,None])*f[None,:,None]
    obs=(x[:,:2]-x[:,2:]*y[:,:2])*f
    _,first,tr=np.unique(ids,return_index=True,return_inverse=True)
    tr=tr.ravel()
    assert np.all(i[ix]==i[ix[first]][tr])
    lookup=np.full((len(first),n),-1,int)
    lookup[tr,j[ix]]=np.arange(N)
    assert np.sum(lookup>=0)==N
    prev=lookup[tr,j[ix]-1]
    sel=np.flatnonzero(prev>=0);before=prev[sel]
    assert np.all(ids[sel]==ids[before])
    # Transport image-plane offsets into the current ray frame. E is the projection at the target observation.
    F=(E[sel]@g[j[ix[before]]].as_matrix()[:,:,:2])/f
    if not transport:F[:]=np.eye(2)
    a=np.broadcast_to(alpha,(N,))[sel]
    if np.any(a):
        s=np.sqrt(1-a*a)
        proj=np.broadcast_to(np.eye(2),(len(sel),2,2)) if axis is None else axis[sel,:,None]*axis[sel,None,:]
        W=np.eye(2)+(1/s-1)[:,None,None]*proj
        L=(a/s)[:,None,None]*(proj@F)
        obs[sel]=np.einsum('nij,nj->ni',W,obs[sel])-np.einsum('nij,nj->ni',L,obs[before])
        prevJ=-(L@E[before])
        E[sel]=W@E[sel]
    have=np.flatnonzero(repeat>0)
    dt=repeat[have]
    D=np.zeros((len(have),2,3))
    D[:,0]=C[have,2]*dt[:,None]/sigma
    J=np.vstack([E,D])/B
    obs=np.vstack([obs,np.c_[dt*x[have,2]/sigma,np.zeros(len(dt))]])
    coeff=1/np.bincount(tr[have])[tr[have]]
    cols=np.r_[ix,ix[have]];tr=np.r_[tr,tr[have]]
    rows=np.arange(len(tr))
    H=sparse.bsr_matrix((J,cols,np.arange(len(rows)+1)),shape=(2*len(rows),3*ne)).tocsr()
    if np.any(a):
        Q=sparse.bsr_matrix((prevJ/B,ix[before],np.r_[0,np.cumsum(prev>=0),np.full(len(have),len(sel))]),shape=H.shape)
        H+=Q.tocsr()
    A=sparse.csr_matrix((np.tile([-1.,1.],ne),(np.repeat(np.arange(ne),2),np.c_[i,j].ravel())),shape=(ne,n))
    P=sparse.kron(A[:,1:],sparse.eye(3),format='csr')
    return (H@P).tocsr(),obs,first,tr,coeff,len(sel)

def fit(i,j,ix,x,y,g,rho,f,B,w,init,ids,alpha,repeat,sigma=.5,transport=True,axis=None):
    H,obs,first,tr,coeff,count=operators(i,j,ix,x,y,g,f,B,ids,alpha,repeat,sigma,transport,axis)
    d=rho[first]*B;w=np.r_[w,coeff];N=len(ids)
    np.testing.assert_allclose(d[tr[:N]],rho*B)
    def cost(p,delta):
        z=(H@p).reshape(-1,2);z[N:,0]+=1/sigma
        r=obs-z*(d+delta)[tr,None]
        sq=dot(r,r)
        return np.sum(w*np.log1p(sq))+np.sum(delta**2)/sigma**2,sq,z,r
    p=init[1:].ravel().copy();delta=np.zeros_like(d)
    old=cost(p,delta)
    Z=sparse.csr_matrix((np.ones(2*len(tr)),np.repeat(tr,2),np.arange(2*len(tr)+1)),shape=(2*len(tr),len(d))).T
    for it in range(5000):
        obj,sq,z,r=old
        weight=w/(1+sq);dis=(d+delta)[tr]
        A=H.T@H.multiply(np.repeat(weight*dis**2,2)[:,None])
        V=Z@H.multiply((z*(weight*dis)[:,None]).reshape(-1,1))
        bb=H.T@(r*(weight*dis)[:,None]).ravel()
        diag=np.bincount(tr,weights=weight*dot(z,z))+1/sigma**2
        rhs=np.bincount(tr,weights=weight*dot(r,z))-delta/sigma**2
        inv=1/diag
        for _ in range(4):
            step=spsolve(A-V.T@V.multiply(inv[:,None]),bb-V.T@(inv*rhs))
            dd=inv*(rhs-V@step)
            active=(d+delta<=.0100001)&(dd<0)
            if not active.any():break
            inv[active]=0.
        rate=1.
        while True:
            newdelta=np.maximum(.01-d,delta+rate*dd)
            new=cost(p+step*rate,newdelta)
            if new[0]<=obj+1.e-9 or rate<1.e-6:break
            rate*=.5
        assert new[0]<=obj+1.e-6
        move=max(norm(step.reshape(-1,3)).max()*rate,np.max(abs(newdelta-delta)))
        p+=step*rate;delta=newdelta;old=new
        if move<1.e-5:break
    return np.vstack([np.zeros(3),p.reshape(-1,3)]),dict(it=it+1,step=move,links=count,clamped=np.mean(d+delta<.0100001))
def run(args):
    s,n,methods=args
    os.chdir(ROOT/s)
    a,m,i,j,ix,g,clock,gt=setup(n)
    f=np.diag(a['K'])[:2];c=a['K'][:2,2]
    def rays(v):return np.c_[(v-c)/f,np.ones(len(v))]
    X=(g[j].inv()*g[i])[ix].apply(rays(a['src'][m]))
    y=a['target'][m];rho=a['rho'][m];w=curve()[a['age'][m]]
    init,_,_=solve(i,j,len(clock),ix,X,rays(y),g,rho,f,w)
    data=np.load('repeat/'+n+'.npz');np.testing.assert_array_equal(data['ix'],a['ix'])
    dt=data['d'][m];src={r['mode']:r for r in csv.DictReader(open(n+'-ablation.csv'))}
    shifts=np.load(n+'-shifts.npz')
    out=[]
    for mode in methods:
        shift=shifts['local' if mode.endswith('local') else 'off']
        alpha={'validate':0,'half':.5,'low':.25,'along_half':.5,'along_high':.9}.get(mode,.75)
        axis=None
        if mode.startswith(('along','across')):
            v=g[j[ix]].inv().apply((init[i]-init[j])[ix])
            h=(v[:,:2]*X[:,2:]-X[:,:2]*v[:,2:])*f
            axis=h/np.maximum(1.e-10,norm(h)[:,None])
            if mode.startswith('across'):axis=axis[:,::-1]*[1,-1]
        q,info=fit(i,j,ix,X,rays(y-shift),g,rho,f,float(a['fxB']),w,init,a['id'][m],alpha,dt,transport=mode!='flat',axis=axis)
        delta=align(q,gt)-gt
        near=np.where(abs(clock[:,None]-clock[None,:]-2.04)<.001)
        if mode=='validate':np.testing.assert_allclose(rms(delta),float(src['off']['ape']),atol=1.e-6)
        out.append(dict(series=s,route=n,platform=src['off']['platform'],mode=mode,poses=len(clock),obs=len(y),ape=rms(delta),rpe=rms(delta[near[0]]-delta[near[1]]),**info))
        print(s,n,mode,round(rms(delta),6),info['it'],flush=True)
    save(n+'-'+methods[0],out)
    return out
if __name__=='__main__':
    import sys
    methods=sys.argv[1:] or ['temporal','temporal_local']
    tasks=cases()
    if 'FIRST' in os.environ:tasks=tasks[:int(os.environ['FIRST'])]
    with ProcessPoolExecutor(3) as pool:
        out=list(pool.map(run,[(s,n,methods) for s,n in tasks]))
    save(methods[0],sum(out,[]))
