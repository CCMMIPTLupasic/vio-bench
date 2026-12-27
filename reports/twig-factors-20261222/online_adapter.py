"""Experimental causal camera/IMU alignment. Times in seconds, body rates in rad/s.
The caller owns raw IMU buffering. There is no reference input or trajectory access.
"""
from dataclasses import dataclass
import numpy as np
from stream_clock import RelativeClock

@dataclass(frozen=True)
class Interval:
    start: float
    stop: float
    shift: float
    shift_sd: float
    edges: np.ndarray
    gyro: np.ndarray
    acc: np.ndarray
    supported: bool

class AlignedIMU:
    """Get zero-order held measurements on an interval, then consume its optical rotation.
    Reset the instance on a clock discontinuity or when the calibration changes.
    """
    def __init__(self):
        self.clock=RelativeClock()
        self.pending=None
    def begin(self,left,right,s,w,a):
        if self.pending is not None:raise RuntimeError('Finish the previous interval first')
        if not (np.isfinite(left) and np.isfinite(right) and left<right and left>=self.clock.last-1.e-7):
            raise ValueError('Non-monotone frame interval')
        s,w,a=map(lambda x:np.asarray(x,dtype=float),(s,w,a))
        if s.ndim!=1 or len(s)<2 or w.shape!=(len(s),3) or a.shape!=w.shape:
            raise ValueError('Expected N times and two N by 3 arrays')
        if not np.all(np.isfinite(s))or np.any(np.diff(s)<=0):raise ValueError('Invalid IMU time')
        d,sd=self.clock.value()
        lo,hi=left+d,right+d
        l,r=s.searchsorted([lo,hi],side='right')
        if l==0 or hi>s[-1]:raise BufferError('Bracketing IMU samples unavailable')
        edges=s[l:r]-d
        edges=edges[(edges>left)&(edges<right-1.e-10)]
        j=np.arange(l-1,l+len(edges))
        span=np.r_[left,edges,right]
        if not (np.isfinite(w[j]).all()and np.isfinite(a[j]).all()):
            raise ValueError('Non-finite measurement')
        valid=s[0]<=left-.016 and s[-1]>=right+.016 and np.max(np.diff(s))<=.05
        self.pending=(left,right,s.copy(),w.copy())
        return Interval(left,right,d,sd,span,w[j].copy(),a[j].copy(),bool(valid))
    def finish(self,visual=None):
        if self.pending is None:raise RuntimeError('Call begin first')
        if visual is not None and np.shape(visual)!=(3,):raise ValueError('Expected a body rotation vector')
        result=self.clock.observe(*self.pending,visual)
        self.pending=None
        return result
