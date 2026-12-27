"""One fixed-grid camera/IMU delay estimator per sensor stream. No motion reference required."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp
from clock_model import prefix,at
from rig.turn_check import _rotation

class RelativeClock:
    """Supply raw unretimed IMU samples bracketing [t0-16 ms,t1+16 ms].
    The value returned by observe is intended for the NEXT interval.
    The current interval must use value() before observe. Positive = IMU later.
    """
    def __init__(self):
        self.grid=np.arange(-16.,17.)*.001
        self.scale=np.deg2rad(2.**np.arange(-9.,1.1,.5))
        self.log=np.zeros((len(self.grid),len(self.scale)))
        self.last=-np.inf
        self.count=0
    def value(self):
        marginal=logsumexp(self.log,axis=1)
        p=np.exp(marginal-logsumexp(marginal))
        mean=p@self.grid
        return float(mean),float(np.sqrt(p@(self.grid-mean)**2))
    def observe(self,t0,t1,stamps,rates,visual):
        if not np.isfinite(t0+t1) or t1<=t0 or t0<self.last-1.e-7:
            raise ValueError('Expect positive, consecutive, non-overlapping intervals')
        self.last=t1
        if visual is None or not np.isfinite(visual).all():return self.value()
        s=np.asarray(stamps)
        if len(s)<2 or t0+self.grid[0]<s[0] or t1+self.grid[-1]>s[-1]:return self.value()
        if np.any(np.diff(s)<=0):raise ValueError('IMU time must increase')
        if np.max(np.diff(s))>.05 or not np.isfinite(rates).all():return self.value()
        poses=prefix(s,rates)
        p=at(np.r_[t0+self.grid,t1+self.grid],s,rates,poses)
        k=len(self.grid)
        error=(p[:k].inv()*p[k:]*Rotation.from_rotvec(visual).inv()).magnitude()
        self.log-=3*np.log(self.scale)+3*np.log1p((error[:,None]/self.scale)**2/3.)
        self.log-=self.log.max()
        self.count+=1
        return self.value()

def optical_rotation(K,C,rows,j):
    """Reuse KLT rows ordered as [source,target,u0,v0,u1,v1,inverse_depth]."""
    r=[]
    for i,k in ((j,j+1),(j+1,j)):
        v=_rotation(rows[(rows[:,0]==i)&(rows[:,1]==k)],K)
        if v is None:return None
        r.append(C*(v if i>k else v.inv())*C.inv())
    return (r[0]*Rotation.from_rotvec(.5*(r[0].inv()*r[1]).as_rotvec())).as_rotvec()
