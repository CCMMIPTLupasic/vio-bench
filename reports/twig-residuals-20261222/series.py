from inputs import *
from scipy.stats import spearmanr
def interp(t,z,y):return np.column_stack([np.interp(t,z,k)for k in y.T])
def imu(s,w,gt,tmin,tmax):
    ts=gt[:,0]
    m=(ts>=max(tmin,s[0]))&(ts<=min(tmax,s[-1]))
    x=ts[m];x0=x[0];Q=R.from_quat(gt[m,4:8]);p=gt[m,1:4]
    # The reference coordinate system is not required to be initially level.
    axis=np.array([0.,0.,1.]) if gt.shape[1]>8 else None
    scale=int(round(.1/np.median(np.diff(x))))
    raw=at(x,s,w,prefix(s,w))
    def run(u):
        z={}
        for tag,k in [('short',scale),('long',scale*10)]:
            i=np.arange(0,len(x)-k,scale);j=i+k;dt=x[j]-x[i]
            valid=abs(dt-.1*k/scale)<.012
            i=i[valid];j=j[valid];dt=dt[valid]
            A=Q[i].inv()*Q[j];B=raw[i].inv()*raw[j]
            err=Q[i].apply((B*A.inv()).as_rotvec())
            project=lambda y:np.rad2deg(dot(Q[i].apply(y.as_rotvec()),u))/dt
            eps=np.rad2deg(dot(err,u))/dt
            z[tag]=np.column_stack([.5*(x[i]+x[j])-x0,project(A),project(B),eps,norm(p[j]-p[i])/dt,np.rad2deg(norm(err))/dt,dt])
        return z
    return run
def velocity(a,path):
    gt=a['gt'];t=path[:,0];s=gt[:,0]
    xyz=path[:,1:4]+R.from_quat(path[:,4:8]).apply(a.get('lever',np.zeros(3)))
    z={}
    for h in (.5,1.,2.):
        x=np.arange(max(t[0],s[0]),min(t[-1],s[-1])-h,.1)
        def rate(tt,y):return norm(interp(x+h,tt,y)-interp(x,tt,y))/h
        est=rate(t,xyz);true=rate(s,gt[:,1:4])
        z['v'+str(int(10*h))]=np.c_[x+.5*h-t[0],true,est,est-true]
    return z
def process(n):
    a=obs(n);t=a['t'];s=a['stamps'];w=a['rates'];gt=a['gt']
    if n in ALL:
        with cwd(P),redirect_stdout(io.StringIO()):
            m=Replay(n,[421]);m.evaluate('base');path=m.paths['base'][421]
    else:path=np.load(P/('held' if n in NEW else 'sensitivity')/(n+'-online.npz'))['base']
    z=velocity(a,path)
    if n in GT:
        sel=(s>=max(t[0],gt[0,0]))&(s<=min(t[-1],gt[-1,0]))
        axis=Slerp(gt[:,0],R.from_quat(gt[:,4:]))(s[sel]).apply(a['acc'][sel]).mean(0)
        axis/=np.linalg.norm(axis)
        z.update(imu(s,w,gt,t[0],t[-1])(axis))
    U=at(t,s,w,prefix(s,w));V=U[:-1].inv()*U[1:]
    y=np.load(P/f'optical/{n}.npz')['pnp'][:,:3]
    mi=np.isfinite(y).all(1)&(t[:-1]>=s[0])&(t[1:]<=s[-1])
    vv=R.from_rotvec(np.nan_to_num(y))
    u=-a['T'][:3,1]
    d=lambda x:np.rad2deg(dot(x.as_rotvec(),u))/np.diff(t)
    gap=d(V*vv.inv());gap[~mi]=np.nan
    mid=.5*(t[:-1]+t[1:])-t[0]
    z['gap']=np.c_[mid,d(V),d(vv),gap]
    if n in GT:
        p,q,valid=truth(a,t);A=q[:-1].inv()*q[1:]
        angle=lambda g:np.rad2deg(norm((g*A.inv()).as_rotvec()))
        k=angle(vv);k[~mi|~valid[:-1]|~valid[1:]]=np.nan
        z['angles']=np.c_[mid,k,angle(V),np.rad2deg(A.magnitude())/np.diff(t),norm(np.diff(p,axis=0))/np.diff(t)]
        z['angles'][~(valid[:-1]&valid[1:]),1:]=np.nan
    print(n,len(z['v10']),np.round(np.percentile(abs(z['v10'][:,3]),[50,95]),4),flush=True)
    np.savez_compressed('series/'+n+'.npz',**z)
def euroc():
    a,b=[np.loadtxt('external/mh05-'+k+'.csv',delimiter=',')for k in ('imu0','state_groundtruth_estimate0')]
    t0=b[0,0];s=(a[:,0]-t0)*1.e-9;w=a[:,1:4]
    gt=np.c_[(b[:,0]-t0)*1.e-9,b[:,1:4],b[:,5:8],b[:,4],b[:,8:]]
    axis=np.array([0.,0.,1.])
    z=imu(s,w,gt,s[0],s[-1])(axis)
    bias=interp(s,gt[:,0],b[:,11:14])
    for tag,v in imu(s,w-bias,gt,s[0],s[-1])(axis).items():z[tag+'bias']=v
    np.savez_compressed('series/mh05.npz',**z)
def summarize():
    rows=[]
    for n in ALL+SPOT+NEW+['mh05']:
        fn=Path('series')/(n+'.npz')
        if not fn.exists():continue
        for tag,y in np.load(fn).items():
            if tag=='angles':continue
            u=y[np.isfinite(y[:,3])];r=u[:,3]
            rows.append(dict(route=n,kind=tag,N=len(u),total=len(y),mean=r.mean(),median=np.median(r),mae=abs(r).mean(),rmse=np.mean(r*r)**.5,med_abs=np.median(abs(r)),p95=np.percentile(abs(r),95),p99=np.percentile(abs(r),99),lag1=np.corrcoef(r[1:],r[:-1])[0,1],rho=spearmanr(abs(r),abs(u[:,1])).statistic))
    save('series_summary.csv',rows)
if __name__=='__main__':
    for n in ALL+SPOT+NEW:
        if not Path('series/'+n+'.npz').exists():process(n)
    if Path('external/mh05-imu0.csv').exists():euroc()
    summarize()
