from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'adaptive'))
import tools.native_joint
from inputs import *
from tools.native_joint import streaming,stereo_runtime,velocity_window as vw,adaptive
from experiment_offset import patch,save,score
from consensus import dual,Guard
from dataclasses import replace
assert str(Path.cwd()/'adaptive') in str(streaming.__file__)
def trial(n):
    a=load(n);f=dict(np.load(folder/(n+'-fit.npz')))
    z=dual(f['t'],f,Guard(paired=True))
    q=dual(f['t'],f,Guard(paired=True,band=0.))
    expected=np.c_[z[:,2],q[:,2]]
    durations=[];targets=[]
    src=stereo_runtime.StereoScale.update
    def timer(self,*args,**kw):
        start=time.perf_counter_ns()
        q=src(self,*args,**kw)
        durations.append((time.perf_counter_ns()-start)/1.e6)
        targets.append(q)
        return q
    def create(*args,**kw):
        s=streaming.PoseStream(*args,**kw)
        s.enable_metric_guard(cams[n][0])
        return s
    if n in e.routes[:6]:
        b=e.read(n)
        with patch.object(e,'PoseStream',create),patch.object(stereo_runtime.StereoScale,'update',timer):
            y,_,_=e.stream(b,'B0')
        ctrl=e.stream(e.read(n),'B0')[0]
    else:
        D,obs=read(n)
        state=adaptive.MotionGate(cams[n][0])
        u=vw.VelocityWindow.advance
        times=a['post'][2::2,0]
        def step(self,pose,*args,**kw):
            if self.scale_motion is None:self.enable_acceleration_gate(.005)
            i=np.searchsorted(times,pose[0]-1.e-7)
            if i<len(times) and abs(times[i]-pose[0])<1e-7:
                self.scale_mean=timer(state,obs[i],D['t'][i*2:i*2+3],D['stamps'],D['rates'],D['T'],D['K'])
            return u(self,pose,*args,**kw)
        with patch.object(vw.VelocityWindow,'advance',step):y=e.window(a,'B0')
        ctrl=e.window(a,'B0')
    np.testing.assert_allclose(targets,expected[:len(targets)],rtol=0.,atol=1.e-9)
    e.validate(ctrl,a['live'])
    e.validate(y,np.load('paths/'+n+'-mix-soft.npz')['p'])
    r=score(n,a,'adaptive',y)
    r.update(n=len(durations),med=float(np.median(durations)),p95=float(np.percentile(durations,95)),active_pct=float(np.mean(np.array(targets)[:,0]!=0)*100))
    np.savez_compressed('paths/'+n+'-runtime-adaptive.npz',p=y,targets=targets,ms=durations)
    print(n,*[round(r[key],4) for key in ('ape','change','med','p95','active_pct')],flush=True)
    return r
if __name__=='__main__':
    for n in sys.argv[1:] or list(cams):
        save('check-'+n+'.csv',[trial(n)])
