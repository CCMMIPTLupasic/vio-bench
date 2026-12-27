"""One causal observation per completed three-frame packet."""
import numpy as np
from scipy.spatial.transform import Rotation
from .stereo_observer import fit
from .consensus import Double,Guard

def rotation(t0,t1,stamps,omega,T):
    lo=np.searchsorted(stamps,t0,side='right')-1
    hi=np.searchsorted(stamps,t1,side='left')
    if lo<0 or t1<=t0 or hi<=lo or t1-stamps[hi-1]>.05:return None
    dt=np.diff(np.r_[t0,stamps[lo+1:hi],t1])
    if dt.max()>.05:return None
    matrices=Rotation.from_rotvec(omega[lo:hi]*dt[:,None]).as_matrix()
    U=T[:3,:3]
    R=U.T
    for M in matrices:R=R@M
    return (R@U).T

class StereoScale:
    """Input inverse depth already includes the camera calibration.

    fb is focal length in pixels times stereo baseline in metres. Only
    rectified stereo is supported. Never apply this to native RGB-D.
    """
    def __init__(self,fb,*,paired=True):
        if not np.isfinite(fb) or fb<=0:raise ValueError('Expected positive fB')
        self.fb=float(fb)
        self.model=Double(Guard(paired=paired))
    def update(self,rows,clock,stamps,rates,T,K):
        if len(clock)!=3 or not (clock[0]<clock[1]<clock[2]):
            raise ValueError('Invalid triplet')
        estimates=np.full((2,4,7),np.nan)
        if rows is not None and len(rows):
            rows=np.asarray(rows,float)
            for i in (0,1):
                R=rotation(clock[i],clock[i+1],stamps,rates,T)
                if R is None:continue
                for direction,(a,b,rel) in enumerate(((i,i+1,R),(i+1,i,R.T))):
                    v=rows[(rows[:,0]==a)&(rows[:,1]==b)]
                    for j,minimum in enumerate((0.,6.)):
                        val=fit(v[:,2:4],v[:,4:6],v[:,6]*self.fb,K,rel,parallax=minimum)
                        if val is not None:estimates[j,2*i+direction]=val
        result=self.model.step(clock[-1],*estimates)[1]
        return result if rows is not None and len(rows) else (0., 0.)
