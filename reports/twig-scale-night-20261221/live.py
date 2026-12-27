from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'candidate'))
import tools.native_joint
from inputs import *
from tools.native_joint import streaming,stereo_runtime,velocity_window as vw
from experiment_offset import patch,save,score
from consensus import dual,Guard
assert str(Path.cwd()/'candidate') in str(streaming.__file__)
def trial(n,paired=True):
    a=load(n);f=dict(np.load(folder/(n+'-fit.npz')))
    z=dual(f['t'],f,Guard(paired=paired))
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
        s.enable_metric_guard(cams[n][0],paired=paired)
        return s
    if n in e.routes[:6]:
        b=e.read(n)
        with patch.object(e,'PoseStream',create),patch.object(stereo_runtime.StereoScale,'update',timer):
            y,_,_=e.stream(b,'B0')
        expected=z[:len(targets),2]
        np.testing.assert_allclose(targets,expected,rtol=0.,atol=1.e-9)
        ctrl=e.stream(e.read(n),'B0')[0]
    else:
        D,obs=read(n)
        state=stereo_runtime.StereoScale(cams[n][0],paired=paired)
        u=vw.VelocityWindow.advance
        times=a['post'][2::2,0]
        def step(self,pose,*args,**kw):
            i=np.searchsorted(times,pose[0]-1.e-7)
            if i<len(times) and abs(times[i]-pose[0])<1e-7:
                self.scale_mean=timer(state,obs[i],D['t'][i*2:i*2+3],D['stamps'],D['rates'],D['T'],D['K'])
            return u(self,pose,*args,**kw)
        with patch.object(vw.VelocityWindow,'advance',step):y=e.window(a,'B0')
        np.testing.assert_allclose(targets,z[:len(times),2],atol=1.e-9,rtol=0.)
        ctrl=e.window(a,'B0')
    e.validate(ctrl,a['live'])
    tag='paired' if paired else 'safe'
    base=Path('paths')/(n+'-double-'+tag+'.npz')
    if base.exists():e.validate(y,np.load(base)['p'])
    elif paired:
        from experiment_offset import replay
        # The independent reference uses the unpatched Python solver in a separate process.
        pass
    r=score(n,a,tag,y)
    r.update(n=len(durations),med=float(np.median(durations)),p95=float(np.percentile(durations,95)),active_pct=float(np.mean(np.array(targets)!=0)*100))
    np.savez_compressed('paths/'+n+'-runtime-'+tag+'.npz',p=y,targets=targets,ms=durations)
    print(n,tag,*[round(r[key],4) for key in ('ape','change','med','p95','active_pct')],flush=True)
    return r
if __name__=='__main__':
    select=sys.argv[1:] or list(cams)
    for n in select:
        save('live-'+n+'.csv',[trial(n,p) for p in (False,True)])
