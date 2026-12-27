import numpy as np
from metric_offset import OnlineOffset
from bias_tracks import relative_rotation

def spatial(A,B,d,K,R):
    f=np.diag(K)[:2]
    x=((A-K[:2,2])/f)@R[:,:2].T+R[:,2]
    y=(B-K[:2,2])/f
    z=(x[:,:2]-x[:,2:]*y)*f
    mask=(np.linalg.norm(z,axis=1)>6)&(d>0)&np.isfinite(d)
    if mask.sum()<20:return None
    d,z,y=d[mask],z[mask],y[mask]
    U=(A[mask,0]-319.5)/320.
    if np.ptp(np.percentile(d,[15,85]))<1 or np.ptp(np.percentile(U,[15,85]))<.4:return None
    M=np.zeros((len(d),2,3))
    M[:,0,0]=f[0];M[:,1,1]=f[1]
    M[:,:,2]=-y*f
    field=np.c_[np.ones(len(U)),U]
    wr=1/np.sqrt(d**2+4)
    t=np.linalg.lstsq((M*(d*wr)[:,None,None]).reshape(-1,3),-(z*wr[:,None]).flatten(),rcond=None)[0]
    b=np.zeros(2)
    for it in range(7):
        a=d+field@b
        u=M@t
        r=z+u*a[:,None]
        J=np.concatenate([M*a[:,None,None],u[:,:,None]*field[:,None,:]],axis=2)
        W=(np.eye(2)[None]-u[:,:,None]*u[:,None,:]/(4+np.sum(u*u,axis=1))[:,None,None])/.36
        res=np.einsum('ij,ijk,ik->i',r,W,r)
        W=W/(1+res/(16 if it<2 else 4))[:,None,None]
        H=np.einsum('ijk,ijl->kl',J,W@J)
        g=-np.einsum('ijk,ij->k',J,np.einsum('ijk,ik->ij',W,r))
        try:
            V=np.linalg.solve(H[:3,:3],H[:3,3:])
            S=H[3:,3:]-H[3:,:3]@V
            if np.min(np.linalg.eigvalsh(S))<.1:return None
            delta=np.clip(np.linalg.solve(S,g[3:]-V.T@g[:3]),-1.5,1.5)
            t+=np.linalg.solve(H[:3,:3],g[:3]-H[:3,3:]@delta)
            b+=delta
        except np.linalg.LinAlgError:return None
        if np.max(abs(b))>6:return None
    if np.min(np.linalg.eigvalsh(S))<1 or (res<9).sum()<20:return None
    return b

def install(cfg,fb,log):
    from tools.native_joint import online_runtime
    start=online_runtime.Session.start
    def begin(session,stamps,loader,pool):
        consumer=session.callback.consumer
        course=consumer.stream.course
        observe=consumer.observe
        center=OnlineOffset()
        tilt=OnlineOffset(horizon=30,minimum=8,max_abs=1.)
        def measure(i):
            rows=observe(i).copy()
            clock=np.asarray(stamps[i:i+3],float)
            votes=[]
            for j in (0,1):
                R=relative_rotation(clock[j],clock[j+1],course.stamps,course.omega,consumer.T)
                if R is None:continue
                for a,b,r in [(j,j+1,R),(j+1,j,R.T)]:
                    q=rows[(rows[:,0]==a)&(rows[:,1]==b)]
                    p=spatial(q[:,2:4],q[:,4:6],q[:,6]*fb,consumer.K,r)
                    if p is not None:votes.append(p)
            zero=center.update(clock[-1],[(p[0],1.) for p in votes])
            slope=tilt.update(clock[-1],[(p[1],1.) for p in votes])
            log.write(' '.join(map(str,[i+2,zero,len(center.history),clock[-1],len(rows),slope,len(tilt.history)]))+'\n')
            rows[:,6]+=(zero+slope*(rows[:,2]-319.5)/320.)/fb
            return rows[rows[:,6]>1.e-5]
        consumer.observe=measure
        return start(session,stamps,loader,pool)
    online_runtime.Session.start=begin
