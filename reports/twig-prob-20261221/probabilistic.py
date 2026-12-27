"""One causal update for the coupled visual/gyro yaw model. Units deg, s.
The scalar channels are *corrections to raw integrated gyro rate*.
No ground truth, file access or dataset identifiers here.
"""
import numpy as np
from collections import deque
from scipy.spatial.transform import Rotation as R

def update(x,P,w,z,sg,sv,c):
    """Prior over gyro correction b, gain k and visual offset v.
    The fourth variable is the white error in the instantaneous gyro correction.
    The rate correction is a linear projection of the augmented state.
    """
    mean=np.r_[x,0.]
    cov=np.zeros((4,4));cov[:3,:3]=P;cov[3,3]=sg*sg
    h=np.array([1.,w,1.,1.-c['share']])
    if not np.isfinite(z+sv):
        return mean,cov,np.nan,np.nan
    d=z-h@mean
    U=cov@h
    S=h@U+sv**2*np.array([1.,c['r']**2])
    lp=-.5*(np.log(2*np.pi*S)+d*d/S)
    weights=np.array([1.-c['p'],c['p']])*np.exp(lp-max(lp))
    nll=-np.log(weights.sum())-max(lp)
    weights/=weights.sum()
    inv=1./S
    precision=weights@inv
    # Match the first two moments of the two conditional Gaussians.
    mean+=U*(d*precision)
    cov+=np.outer(U,U)*(-precision+d*d*(weights@(inv-precision)**2))
    return mean,cov,weights[1],nll

def estimate(o,c,mode='joint',tau=np.inf):
    """Filter one sequence. The running limit in the old yaw module is not applied."""
    cfg=dict(c)
    if mode=='independent':cfg['share']=0.
    if mode=='plain':cfg.update(share=0.,p=0.)
    if mode=='gauss':cfg['p']=0.
    if mode=='ou':tau=60.
    x=np.array([0.,cfg['k'],cfg['mu'] if mode not in ('plain','zero') else 0.])
    initial=np.array([cfg['b_sd']**2,cfg['k_sd']**2,0. if mode in ('plain','fixed') else cfg['v_sd']**2])
    P=np.diag(initial)
    output=[]
    for i,dt in enumerate(o['dt']):
        w=o['omega'][i];old=o['old'][i]
        if not np.isfinite(w+old):
            output.append([np.nan]*10);continue
        rho=np.exp(-dt/tau)
        x[0]*=rho;P[0,:]*=rho;P[:,0]*=rho;P[0,0]+=initial[0]*(1.-rho**2)
        g=np.hypot(cfg['gyro'][0],cfg['gyro'][1]*o['jitter'][i])
        s=np.linalg.norm(np.array([1.,o['sigma'][i],o['rev'][i],o['repro'][i]])*cfg['coef'])
        if mode=='plain':s=o['sigma'][i]
        z=o['z'][i]-old if mode!='prior' else np.nan
        m,V,broad,nll=update(x,P,w,z,g,s,cfg)
        x=m[:3].copy();P=V[:3,:3].copy()
        h=np.array([1.,w,0.,1.])
        output.append([old+h@m,np.sqrt(h@V@h),*m,np.sqrt(P[0,0]),np.sqrt(P[1,1]),broad,nll])
    return np.array(output)

class YawTurn:
    """Replace the extra heading module, keeping the original tilt and velocity stages."""
    def __init__(self,rates,raw,anchored=False):
        self.rates=rates
        self.raw=raw
        self.anchored=anchored
        self.angle=0.
        self.turns=deque()
        self.prev=None
        self.index=0
        self.correction=R.identity()
    def push(self,native):
        pass
    def advance(self,pose,valid,impulse):
        t=pose[0];r=R.from_quat(pose[4:])
        if self.prev is None:
            self.pos=pose[1:4].copy()
        else:
            self.turns.popleft()
            t0,p0,last,ok=self.prev
            dt=t-t0
            mag=np.linalg.norm(impulse)
            z=self.rates[self.index];gyro=self.raw[self.index];self.index+=1
            if dt<1 and ok and valid and mag>1e-6 and np.isfinite(z) and np.isfinite(gyro).all():
                axis=impulse/mag
                change=0. if self.anchored else (last*R.from_rotvec(gyro)*r.inv()).as_rotvec()@axis
                self.angle+=change+np.deg2rad(z)*dt
                self.correction=R.from_rotvec(self.angle*axis)
            self.pos+=self.correction.apply(pose[1:4]-p0)
        self.prev=(t,pose[1:4].copy(),r,valid)
        return np.r_[t,self.pos,(self.correction*r).as_quat()]
