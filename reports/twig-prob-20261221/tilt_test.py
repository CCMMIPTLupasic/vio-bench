"""Experimental gravity corrections, using current and previous samples only."""
from native.tilt_observer import TiltObserver,_unit,cap,_mv
import numpy as np
class TiltTest(TiltObserver):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.filtered=np.zeros(3)
    def advance(self,state,q,frame,valid,acc,speed,slow):
        dt=state.time-self.previous[0] if self.previous else 0.
        original=super().advance(state,q,frame,valid,acc,speed,slow)
        ref=_unit(self.reference)
        if np.linalg.norm(ref)<.9 or not valid:
            self.filtered.fill(0.)
            return original
        # The fast branch of the baseline already corrects short-term changes.
        full=cap(_mv(np.eye(3)-np.outer(ref,ref),self.x[:3]),.065)
        extra=self.weight*full
        if self.mode=='full':return (1-self.weight)*slow+extra
        beta=np.exp(-dt/self.span)
        self.filtered=beta*self.filtered+(1-beta)*extra
        ratio=(speed/3.)**4
        if self.mode=='low':return original+ratio/(1.+ratio)*self.filtered
        if self.mode=='long':return original+ratio/(1.+ratio)*extra
        if self.mode=='off':return original
        raise ValueError(self.mode)
