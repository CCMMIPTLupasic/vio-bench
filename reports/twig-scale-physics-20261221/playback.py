"""Re-run the archived TWIG windows, holding optical inputs and turn cues fixed."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'twig-scale-night-20261221'
sys.path[:0]=[str(OLD),str(ROOT.parent/'twig-disparity-20261220')]
from validate_candidate import e,load,save,independent,cams,TurnConsensus,GyroTilt,VelocityWindow
from tools.native_joint import velocity_window as vw,metric_stereo as ms
from tools.native_joint.motion_scale import MotionScale
from unittest.mock import patch
from scipy.spatial.transform import Rotation
import numpy as np

def replay(n,a,rule=None):
    z=np.load(OLD/f'klt_turn/{n}.npz')
    directions=[Rotation.from_rotvec(x) if ok else None for x,ok in zip(z['increments'],z['valid'])]
    targets=np.load(OLD/f'paths/{n}-release-extended20.npz')['targets']
    w=VelocityWindow(a['stamps'],a['acc'],observer=True)
    turn=TurnConsensus();turn.turns.extend(directions);tilt=GyroTilt(speed_mps=3.)
    w.enable_acceleration_gate(.005);w.require_motion=True
    rows=[]; poses=[]; N=len(targets)
    f=np.full((N,3),np.nan); b=np.zeros(N); r=np.full(N,np.nan); info=np.zeros(N)
    base=MotionScale.update
    def update(self,nodes):
        b[j]=base(self,nodes);info[j]=self.info
        if self.recent[-1].time-self.recent[0].time>=4.8:
            r[j]=.5*(self._measure(self.recent)[0]+self._measure([x for x in self.recent if self.recent[-1].time-x.time<=3])[0])
        return b[j]
    original=w.gravity.advance
    def capture(*args):
        p=original(*args);poses.append(p.copy());return p
    def support(guard,s,bias,t,require):
        return rule(j,s)
    with patch.object(w.gravity,'advance',capture),patch.object(MotionScale,'update',update if rule is None else lambda self,nodes:0.),patch.object(ms,'supported',support if rule is not None else ms.supported):
        for i,(before,raw,g) in enumerate(zip(a['pre'],a['native'],a['gyro'])):
            turn.push(raw);j=(i-1)//2
            if i%2==1:w.stereo_cue=targets[j]
            C=a['cov'][j] if i else None
            if C is not None and np.isnan(C).all():C=None
            v=tilt.advance(before,g[:4],bool(g[4]),w.impulse)
            u=turn.advance(v,bool(g[4]),w.impulse)
            rows.extend(w.advance(u,g[:4],bool(g[4]),a['log'][j,1] if i else 1.,C))
            if i and i%2==0 and w.nodes:f[j]=w.nodes[-1].force_mean
    assert not turn.turns
    p=e.publish(a,np.array(rows))
    return p,dict(poses=np.array(poses),f=f,b=b,raw=r,info=info,s=targets[:,1])
if __name__=='__main__':
    (ROOT/'cache').mkdir(exist_ok=True)
    for n in cams:
        a=load(n); p,c=replay(n,a)
        ref=np.load(OLD/f'paths/{n}-strict.npz')['p']
        e.validate(p,ref)
        np.savez(ROOT/f'cache/{n}.npz',**c)
        print(n,e.score(a,p)['ape'],np.sum(np.isnan(c['f'][:,0])),np.round(np.percentile(c['b']*100,[5,50,95]),3),np.round(np.percentile(c['s']*100,[5,50,95]),3),flush=True)
