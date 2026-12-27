"""Test a complementary correction of yaw using already calibrated gyro increments."""
from release_test import *
from tools.native_joint.gyro_tilt import GyroTilt
from experiment_offset import independent
from scipy.spatial.transform import Rotation as R
outdir=Path('yaw');outdir.mkdir(exist_ok=True)
class Heading:
    def __init__(self,tau,gain,speed):
        self.tau=tau;self.gain=gain;self.speed=speed;self.prev=None;self.frame=None
        self.res=0.;self.delta=np.zeros(3);self.yaw=0.
    def step(self,pose,gyro,impulse,tilt):
        rot=R.from_quat(pose[4:])
        frame=rot*R.from_quat(gyro[:4]).inv() if gyro[4] else None
        if self.prev is None:self.pos=pose[1:4].copy()
        delta=np.zeros(3)
        if self.prev is not None:
            dt=pose[0]-self.prev[0]
            if frame is None or self.frame is None or dt>=1. or np.linalg.norm(impulse)<1.e-6:
                self.res=0.
            else:
                up=impulse/np.linalg.norm(impulse)
                e=(self.frame*frame.inv()).as_rotvec()@up
                decay=np.exp(-dt/self.tau)
                self.res=(self.res+e)*decay
                weight=(tilt.tau-1.)/14. if self.speed else 1.
                delta=np.clip(self.gain*weight*self.res,-.05,.05)*up
            self.pos+=R.from_rotvec(.5*(self.delta+delta)).apply(pose[1:4]-self.prev[1:4])
        self.prev=pose.copy();self.delta=delta;self.frame=frame
        return np.r_[pose[0],self.pos,(R.from_rotvec(delta)*rot).as_quat()]
def replay(n,a,tau,gain,speed,targets):
    w=vw.VelocityWindow(a['stamps'],a['acc'],observer=True)
    gy=GyroTilt(speed_mps=3.)
    yaw=Heading(tau,gain,speed)
    rows=[];delta=[]
    if targets is not None:w.enable_acceleration_gate(.005)
    for i,(p,g) in enumerate(zip(a['pre'],a['gyro'])):
        v=gy.advance(p,g[:4],bool(g[4]),w.impulse)
        u=yaw.step(v,g,w.impulse,gy)
        delta.append(yaw.res)
        j=(i-1)//2
        C=a['cov'][j] if i else None
        if C is not None and np.isnan(C).all():C=None
        if targets is not None and i:w.stereo_cue=targets[j]
        rows.extend(w.advance(u,g[:4],bool(g[4]),a['log'][j,1] if i else 1.,C))
    return e.publish(a,np.array(rows)),np.array(delta)
def evaluate(n):
    a=load(n);ref=a['live'];obs=None
    if n in cams:
        data=np.load('paths/'+n+'-release-extended20.npz');ref=data['p'];obs=data['targets']
    base=e.score(a,ref)['ape'];rows=[]
    for tau,gain,speed in [(1.,0.,False)]+[(s,g,d) for s in (1.,5.,15.,45.) for g,d in [(1.,False),(-.5,False),(1.,True)]]:
        p,u=replay(n,a,tau,gain,speed,obs)
        if not gain:e.validate(p,ref)
        r=e.score(a,p)
        rows.append(dict(route=n,tau=tau,gain=gain,speed=int(speed),**r,pct=100*(r['ape']/base-1),yaw_p95=np.rad2deg(np.percentile(abs(u),95))))
    save(str(outdir/f'{n}.csv'),rows)
    print(time.strftime('%H:%M:%S'),n,[round(float(r['ape']),3) for r in rows],flush=True)
if __name__=='__main__':
    for n in sys.argv[1:] or list(cams)+['garden','park','grass1','grass2','rough']:evaluate(n)
