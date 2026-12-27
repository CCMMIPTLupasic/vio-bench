"""Combine stereo evidence with a bounded acceleration-based consistency check."""
from dataclasses import replace
from .consensus import Guard,Double
from .stereo_runtime import StereoScale

class MotionGate(StereoScale):
    def __init__(self,fb):
        super().__init__(fb,paired=True)
        self.model=Alternatives()
class Alternatives:
    def __init__(self):
        cfg=Guard(paired=True)
        self.tight=Double(cfg)
        self.relaxed=Double(replace(cfg,band=0.))
    def step(self,t,wide,fast):
        return None,(self.tight.step(t,wide,fast)[1],self.relaxed.step(t,wide,fast)[1])

def permitted(guarded,relaxed,bias,threshold):
    if relaxed*bias<=0.:return guarded
    w=bias*bias/(bias*bias+threshold*threshold)
    return guarded+w*(relaxed-guarded)
