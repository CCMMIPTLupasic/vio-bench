"""Known disturbances for the post-graph estimator. No GT used to generate them."""
from robust import *
from vertical_bias import estimate,orientation
from tools.native_joint.gyro_tilt import GyroTilt
from tools.native_joint.streaming import TiltStream
import csv,sys,time,hashlib
def smoothstep(x):
    x=np.clip(x,0.,1.);return x*x*(3.-2.*x)
def damaged(a,case,seed):
    rng=np.random.default_rng(seed)
    q=R.from_quat(a['pre'][:,4:]);t=a['pre'][:,0];s=t-t[0];duration=s[-1]
    d=np.zeros((len(t),3));dg=np.zeros_like(d);force=a['acc'].copy()
    axes=q[0].as_matrix()@a['T'][:3,:3]
    side,up,front=axes.T
    sign=rng.choice([-1.,1.])
    roll=rng.uniform(-np.pi,np.pi)
    axis=side*np.cos(roll)+front*np.sin(roll)
    amp=np.deg2rad(rng.uniform(1.,4.))
    start=rng.uniform(.06,.27)*duration
    def add(x,v):return x[:,None]*v
    if case in ('pitch','roll','mixed'):
        angle=sign*amp*smoothstep((s-start)/(.55*duration))
        d+=add(angle,side if case=='pitch' else front if case=='roll' else axis)
    if case in ('bump','mixed'):
        period=rng.uniform(4.,12.)
        phase=(s-start)%period/period
        angle=sign*.5*amp*np.sin(phase*np.pi)**2*(s>start)
        d+=add(angle,axis)
    if case=='turn':
        # A local tilt error correlated with camera heading.
        view=q.apply(a['T'][:3,2])
        angle=sign*amp*dot(view,side)
        d+=add(angle,axis)
    if case in ('gyro','mixed'):
        bg=axis*np.deg2rad(rng.uniform(.006,.035))*sign
        # Integrate a fixed body rate error in gyro coordinates, first order.
        g=R.from_quat(a['gyro'][:,:4])
        body=q[0].inv().apply(bg)
        dg=cum(g[:-1].apply(body)*np.diff(s)[:,None])
    if case in ('acc','mixed'):
        force+=rng.uniform(.04,.18)*unit(rng.normal(size=3))
    if case=='accwalk':
        x=a['stamps']-t[0]
        u=np.linspace(-2.,duration+2.,int(duration/10.)+3)
        f=np.cumsum(rng.normal(0.,.014,(len(u),3)),axis=0)
        force+=np.stack([np.interp(x,u,v) for v in f.T],axis=1)
    if case=='timing':
        sh=sign*rng.uniform(.005,.025)
        force=np.stack([np.interp(a['stamps']-sh,a['stamps'],v) for v in force.T],axis=1)
    if case=='clean':return a
    z=dict(a,pre=rotate(a['pre'],d),gyro=a['gyro'].copy(),acc=force)
    if np.any(d):
        P=np.broadcast_to(np.eye(10),a['cov'].shape).copy()
        P[:,:3,:3]=R.from_rotvec(d[1::2]).as_matrix()
        P[:,3:6,3:6]=R.from_rotvec(d[2::2]).as_matrix()
        z['cov']=mm(mm(P,a['cov']),tr(P))
    if np.any(dg):
        z['gyro'][:,:4]=(R.from_rotvec(dg)*R.from_quat(a['gyro'][:,:4])).as_quat()
    # Full replay of both tilt estimators; no use of output positions or truth.
    stream=GyroTilt();gravity=TiltStream(a['stamps'],force,3.,reference_tau_s=15.)
    post=[];tilt=[];y=[]
    for row,g in zip(z['pre'],z['gyro']):
        out=stream.advance(row,g[:4],g[4]>0,gravity.impulse)
        post.append(out)
        y.append(gravity.advance(out))
        tilt.append(np.r_[gravity.impulse,gravity.delta,gravity.up_sum,stream.delta])
    z.update(post=np.array(post),tilt=np.array(tilt),y=np.array(y))
    return z
def adaptive(z,frame='visual',power=1.,min_speed=3.,tau=5.,scale=.05,local_weight=1.,band=40.,limit=.05):
    # Compare independent endpoints of two windows to suppress a high-frequency
    # gravity update when the direction estimate is inconsistent.
    t=z['t']
    g,ok,v,m=window(z,5.,1.5,frame)
    short,ready,_,_=window(z,2.,.8,frame)
    ref=unit(np.cumsum(g*(ok*np.exp(-(t-t[0])/tau))[:,None],axis=0))
    tilt=np.cross(g,ref)
    high=np.cross(short,trend(t,short,ready,band,1.))
    w=1./(1.+(v/min_speed)**4)
    floor=ok*w*np.minimum(1.,limit/np.maximum(norm(tilt),1.e-9))
    agree=1./(1.+(norm(np.cross(short,g))/scale)**2)**power
    top=ready*(1.-w)*agree*local_weight*np.minimum(1.,limit/np.maximum(norm(high),1.e-9))
    return tilt*floor[:,None]+high*top[:,None]
def estimator(a):
    z=prep(a)
    for k in ['pre','post','y']:yield k,a[k]
    y=rotate(a['post'],Vertical().delta(z));yield 'proposed',y
    yield 'low',rotate(a['post'],Vertical(strength=0.).delta(z))
    yield 'gyro',rotate(a['post'],adaptive(z,'gyro'))
    yield 'agree',rotate(a['post'],adaptive(z,scale=.012))
    yield 'slow_guard',rotate(a['post'],adaptive(z,scale=.02,min_speed=4.))
    yield 'no_speed',rotate(a['post'],solve(z,frame='visual',integral='avg',speed=1.e6,smooth=1.5,tau=5.))
    yield 'larger',rotate(a['post'],Vertical(cap=.09).delta(z))
    yield 'bias',rotate(a['post'],orientation(z,estimate(z,frame='visual')[0]))
    o=observations(a,y)
    for key,c,r in [('joint',Options(unc=2.),o),('fixed',Options(prior='fixed'),o),('bounded',Options(unc=2.),clipped(o))]:
        h,bias=history(a,r,c,nlag=4)
        yield key,aggregate(y,h,4)
        if key=='joint':
            yield 'last',revise(y,h,0)
            yield 'step',aggregate(y,h,4,turn=0.)
            yield 'rot',revise(y,h,0,scale=0.)
def record(a,clean,z,case,k):
    rows=[]
    # Reference up belongs to the unchanged trajectory. It is not an estimator input.
    up=unit(a['tilt'][-1,:3])
    for key,y in estimator(z):
        target=clean[key]
        rot=(R.from_quat(y[:,4:])*R.from_quat(target[:,4:]).inv()).as_rotvec()
        tilt=np.degrees(rot-dot(rot,up)[:,None]*up)
        centered=tilt-tilt.mean(0)
        # Comparison to original after removing a common rigid coordinate transformation.
        p=publish(z,y)
        from analyze_run import align
        x=publish(a,target)
        shift=rms(align(p[:,1:4],x[:,1:4])-x[:,1:4])
        rows.append(dict(case=case,rep=k,angle=rms(tilt),drift=rms(centered),
                response=shift,**evaluate(z,y,key)))
    return rows
def run_recovery(count):
    folder=root/'recovery';folder.mkdir(exist_ok=True)
    inputs=[load(n,v) for v in ['main','wide'] for n in routes]
    cache={(a['ds'],a['variant']):dict(estimator(a)) for a in inputs}
    for k in range(count):
        for case in ('pitch','roll','bump','turn','gyro','acc','accwalk','timing','mixed'):
            for a in inputs:
                n,v=a['ds'],a['variant']
                path=folder/f'{case}-{v}-{k:03d}-{n}.csv'
                if path.exists():continue
                if time.time()>1797547450:return
                seed=int.from_bytes(hashlib.sha256(f'cal-{n}-{case}-{k}'.encode()).digest()[:4],'little')
                t=time.perf_counter();z=damaged(a,case,seed)
                write(path,record(a,cache[n,v],z,case,k))
                print(path.name,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':run_recovery(int(sys.argv[1]))
