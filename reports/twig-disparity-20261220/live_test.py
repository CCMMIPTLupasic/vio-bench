import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'candidate'))
import tools.native_joint
from data import *
from tools.native_joint import streaming,stereo_scale
import time,inspect
assert 'candidate' in streaming.__file__
durations=[];targets=[]
orig=stereo_scale.StereoScale.update
def timed(obj,*args):
    t=time.perf_counter()
    res=orig(obj,*args)
    durations.append((time.perf_counter()-t)*1.e3);targets.append(res)
    return res
def current(*args,**kwargs):
    s=streaming.PoseStream(*args,**kwargs)
    s.enable_stereo_scale(63.45581447888104,1.5)
    return s
if __name__=='__main__':
    a=e.read('m3ed')
    with patch.object(e,'PoseStream',current),patch.object(stereo_scale.StereoScale,'update',timed):
        p,_,_=e.stream(a,'B0')
    v=np.load(root/'runs/m3ed-rebuilt.npz')
    np.testing.assert_allclose(targets,v['trace'][:len(targets),2],atol=1.e-10)
    print(e.validate(p,v['p']))
    print(e.score(a,p))
    print(len(durations),np.percentile(durations,[50,95]))
    np.savez_compressed(root/'tree-live.npz',p=p,ms=durations,targets=targets)
    for n in runs:
        a=load(n);s=np.load(root/'runs'/(n+'-soft.npz'))
        u=vw.VelocityWindow.advance
        times=a['post'][2::2,0]
        def step(self,pose,*args,**kw):
            i=np.searchsorted(times,pose[0])
            self.scale_mean=s['trace'][i,2]
            return u(self,pose,*args,**kw)
        with patch.object(vw.VelocityWindow,'advance',step):
            y=e.window(a,'B0')
        print(n,e.validate(y,s['p']),flush=True)
        e.validate(e.window(a,'B0'),a['live'])
