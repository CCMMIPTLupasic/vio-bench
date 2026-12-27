"""Estimate a spatially varying disparity error on stored KLT tracks, without reference depths."""
import numpy as np,zipfile,io,csv
from metric_offset import OnlineOffset, solve_pair
from bias_tracks import relative_rotation
from depth_compare import routes
from check_depth import read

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

def estimate(ds):
    with zipfile.ZipFile('observed.zip') as archive:
        z=np.load(io.BytesIO(archive.read('probe'+ds+'/'+ds+'.npz')))
        K=z['K'];flow=z['flow'].astype(float)
    imu=np.load('gyro-'+ds+'.npz')
    T,stamps,omega=[imu[k] for k in ['T','stamps','rates']]
    base=OnlineOffset();center=OnlineOffset()
    roll=OnlineOffset(horizon=30,minimum=8,max_abs=1.)
    paired=OnlineOffset()
    out=[]
    for q in np.split(flow,np.where(np.diff(flow[:,0])!=0)[0]+1):
        k=int(q[0,0]);t=k*.12
        R=relative_rotation(t,t+.12,stamps,omega,T)
        if R is None:continue
        A,B,d=q[:,1:3],q[:,3:5],q[:,5]
        p=spatial(A,B,d,K,R)
        slope=roll.update(t,[] if p is None else [(p[1],1)])
        c=center.update(t,[] if p is None else [(p[0],1)])
        b=base.update(t,[solve_pair(A,B,d,K,R)])
        new=paired.update(t,[solve_pair(A,B,d+slope*(A[:,0]-319.5)/320.,K,R)])
        out.append([k+1,b,c,slope,new,p is not None])
    return np.array(out)
def evaluate(ds,h):
    zfile,tag,c=routes[ds]
    _,a,fb=read(zfile,tag)
    x,y,d,g,support,spread,lx,ly,ok,k,dt=a
    m=(support>=5)&(spread<1.10)
    k,d,g,x=[v[m] for v in (k,d,g,x)]
    ids=[i for i in np.split(np.arange(len(k)),np.where(np.diff(k))[0]+1) if len(i)>=10]
    ix=np.searchsorted(h[:,0],k,side='right')-1
    a,b,u,p=np.where(ix[:,None]>=0,h[ix,1:5],0.).T
    slope=u*(x-319.5)/320.
    rows=[]
    for name,q in [('scalar',a),('tilt',b+slope),('only_slope',a+slope),('refit',p+slope)]:
        rel=100*abs(g/np.maximum(d+q,.01)-1.)
        err=g-d-q
        frames=np.array([[np.median(rel[i]),np.median(abs(err[i])),np.median(abs(err[i]-np.median(err[i])))] for i in ids])
        rows.append(dict(ds=ds,model=name,n_frames=len(ids),pairs=len(h),usable=int(h[:,5].sum()),median_tilt=np.median(h[:,3]),medrel=np.median(frames[:,0]),medae=np.median(frames[:,1]),within_frame=np.median(frames[:,2])))
    return rows
if __name__=='__main__':
    history={ds:estimate(ds) for ds in ('m3ed','sand','ponds')}
    np.savez_compressed('tilt.npz',**history)
    rows=[r for ds,h in history.items() for r in evaluate(ds,h)]
    with open('tilt.csv','w') as stream:
        w=csv.DictWriter(stream,rows[0].keys());w.writeheader();w.writerows(rows)
