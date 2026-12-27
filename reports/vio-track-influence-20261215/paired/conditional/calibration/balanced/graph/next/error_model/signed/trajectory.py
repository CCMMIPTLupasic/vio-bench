"""Replay the three response laws on the same streaming TWIG postprocessor."""
import sys
from scipy.spatial.transform import Rotation
from models import *
from tools.native_joint.streaming import CourseStream
from run_stream import replay
from score import score

def trial(a,obs,kind,mode):
    normal=CourseStream._interval
    axis=a['T'][:3,1]
    origin=a['native'][0,0]
    coeff=[]
    used=0
    def interval(self,t0,t):
        nonlocal used
        raw,packet,heading=normal(self,t0,t)
        if self.anchor is None:return raw,packet,heading
        residual=mode=='after_bias'
        if len(coeff)==0 or coeff[-1][0]!=self.changed_at:
            avail=obs[obs[:,1]<=self.changed_at-origin+1.e-7][-1024:]
            assert len(avail)>=10
            shift=float(self.bias@axis) if residual else 0.
            p=solve(avail[:,2]-shift,avail[:,3]+shift,kind)
            coeff.append((self.changed_at,p))
        dt=t-t0
        h=heading.as_rotvec()
        x=float((h if residual else raw.as_rotvec())@axis)/dt
        new=(x+predict(coeff[-1][1],x,kind))*dt
        used+=1
        return raw,packet,Rotation.from_rotvec(h+(new-h@axis)*axis)
    CourseStream._interval=interval
    try:
        p,y,h=replay(a,'balanced-turn',turn=False)
    finally:
        CourseStream._interval=normal
    return p,y,coeff,used

