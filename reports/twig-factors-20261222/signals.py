"""Generate observations without labels, then produce separate angular references.
The same camera model, gyro quadrature and KLT estimator are run on calibration and evaluation inputs."""
from gravity import *
from angular import camera_rotation
from angles import oriented
from prior import CAL
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import gaussian_filter1d
SPOT=['spot_easy','spot_hard']
MOTION=list(CAL)+FOUR+SPOT
def data(n):
    if n in ALL:
        a=dict(np.load(OLD/f'inputs/{n}-ref.npz'))
        o=dict(np.load(OLD/f'inputs/{n}-obs.npz'))
        a.update(K=o['K'],T=o['T'],fb=FB[n],rows=o['rows'],cut=o['cut'],t=a['pre'][:,0])
        end=len(a['stamps'])
        np.testing.assert_allclose(a['stamps'],o['stamps'][:end],atol=1.e-7,rtol=0.)
        a['gstamps']=o['stamps']
        a.update(rates=o['rates'][:end])
        return a
    return dict(np.load(OLD/f'extra/{n}.npz'))
def dot(x,y):return np.sum(x*y,axis=-1)
def projections(A,up):
    return A.inv().apply(up)
def imu_at(t,s,f):
    idx=np.searchsorted(s,t,'right')-1
    seq=np.r_[np.zeros((1,3)),np.cumsum(np.diff(s)[:,None]*f[:-1],axis=0)]
    idx=idx.clip(0,len(s)-1)
    return seq[idx]+f[idx]*(t-s[idx])[:,None]
def rolling_up(raw,t,s,a):
    # Transport specific force into a common frame using the IMU only.
    G=chain(raw)
    F=ForceIntegral(s,a)
    imp=[]
    for ti,g in zip(t,G):
        F.advance(ti,g)
        imp.append(F.impulse.copy())
    imp=np.array(imp);st=t.searchsorted(t-6.5)
    u=unit(imp-imp[st])
    init=unit(a[max(0,np.searchsorted(s,t[0],'right')-1)])
    u[np.linalg.norm(u,axis=1)<.5]=init
    return G.inv().apply(u)
def compute(n):
    a=data(n);t=a['t'];s=a['stamps'];w=a['rates'];acc=a['acc'];T=a['T'];C=R.from_matrix(T[:3,:3])
    raw=[];vis=[]
    obs=np.split(a['rows'].astype(float),a['cut'][:-1])
    for i,(l,r) in enumerate(zip(t[:-1],t[1:])):
        H=camera_rotation(l,r,a.get('gstamps',s)[:len(w)],w,T);v=None
        if H is not None:
            x=obs[i//2];j=i%2
            both=[x[(x[:,0]==p)&(x[:,1]==q)]for p,q in [(j,j+1),(j+1,j)]]
            v=oriented(H,both,a['K'],C,a['fb'])
        raw.append((C*R.from_matrix(H).inv()*C.inv()).as_rotvec()if H is not None else np.full(3,np.nan))
        vis.append(v.as_rotvec()if v is not None else np.full(3,np.nan))
    raw=np.array(raw);vis=np.array(vis)
    ok=np.isfinite(raw).all(1);g=R.from_rotvec(np.nan_to_num(raw))
    delta=R.from_rotvec(np.nan_to_num(vis))*g.inv()
    u=rolling_up(np.nan_to_num(raw),t,s,acc)[:-1]
    y=angle(delta,u);y[~np.isfinite(vis).all(1)]=np.nan
    dt=np.diff(t)
    f=np.diff(imu_at(t,s,acc),axis=0)/dt[:,None]
    iw=(s.searchsorted(t,'right')-1).clip(0,len(s)-1)
    jitter=dot(g.apply(w[iw[1:]])-w[iw[:-1]],u)
    cam=C.inv().apply(np.nan_to_num(raw))
    ac=C.inv().apply(f)
    omega=dot(raw,u)
    outputs=dict(dt=dt,raw=raw,vis=vis,up=u,turn=omega,visdiff=y,ok=ok,cam=cam,force=ac,jitter=jitter,t=t)
    if n in ALL:
        native=np.load(OLD/f'result/{n}-angles.npz')['base']
        np.testing.assert_allclose(native,vis,atol=1.e-7,equal_nan=True)
        np.testing.assert_allclose(raw,np.load(OLD/f'result/{n}-epi.npz')['gyro'],atol=1.e-7,equal_nan=True)
    np.savez_compressed('signals/'+n+'.npz',**outputs)
    if n in MOTION:
        gt=a['gt'];F=Slerp(gt[:,0],R.from_quat(gt[:,4:]))
        sel=(s>=max(t[0],gt[0,0]))&(s<=min(t[-1],gt[-1,0]))
        axis=unit(F(s[sel]).apply(acc[sel]).mean(0))
        G=F(t.clip(gt[0,0],gt[-1,0]))
        valid=(t[:-1]>=gt[0,0])&(t[1:]<=gt[-1,0])&ok
        d=G[:-1]*g*G[1:].inv()
        error=angle(d,axis);error[~valid]=np.nan
        local=angle(G[:-1].inv()*d*G[:-1],u);local[~valid]=np.nan
        np.savez_compressed('signals/'+n+'-judge.npz',axis=axis,body=G.inv().apply(axis),error=error,local=local,valid=valid)
    print(n,len(t)-1,ok.sum(),np.isfinite(y).sum(),flush=True)
if __name__=='__main__':
    Path('signals').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2)as pool:list(pool.map(compute,list(CAL)+ALL+SPOT))
