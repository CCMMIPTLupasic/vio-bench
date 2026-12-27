"""TWIG per-pair heading correction. State is expressed in the base pose frame."""
from collections import deque
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp
from integral import AccumulatedError
from ray_fit import unit
from condition import Conditional
class Vertical:
    """Subtract change in chord velocity from mean integrated specific force."""
    def __init__(self):
        self.short=deque()
        self.long=deque()
        self.start=None
    def push(self,t,position,impulse,second):
        if self.start is None:self.start=t
        self.short.append((t,position.copy(),second.copy()))
        while self.short[0][0]<t-.5:self.short.popleft()
        t0,p,j=self.short[0]
        v=(second-j-position+p)/max(.001,t-t0)
        self.long.append((t,impulse.copy(),v))
        while self.long[0][0]<t-6.5:self.long.popleft()
        s,a,w=self.long[0]
        up=impulse-a if s==self.start else v-w
        return unit(up) if np.linalg.norm(up)>1.e-10 else np.array([0.,-1.,0.])
class Discrepancy:
    def __init__(self,fit,reference):
        self.c=fit['c']
        S=np.asarray(fit['mixture']['cov'])
        self.var=S[:,1,1]
        self.gain=-S[:,0,1]/self.var
        self.logs=np.log(fit['mixture']['prob'])-.5*np.log(self.var)
        self.df=reference['df'];self.sd=reference['sd']
        nodes,w=np.polynomial.legendre.leggauss(64)
        self.scales=np.tan(np.pi*(nodes+3)/8)
        self.log=np.log(.5*w)
    def advance(self,dt,diff,turn,visual):
        # radians at interface, fitted units deg and deg/s
        x=np.rad2deg(visual)
        z=(x/dt/self.sd)**2/self.df
        self.log+=-np.log(self.scales)-.5*(self.df+1)*(np.log1p(z/self.scales**2)-np.log1p(z))
        prob=np.exp(-np.logaddexp(0.,logsumexp(self.log)))
        prior=self.c*turn
        logs=self.logs-.5*np.rad2deg(visual-prior)**2/self.var
        gain=np.exp(logs-logsumexp(logs))@self.gain
        return prob*(diff+prior+gain*(visual-prior)),prob,gain
class RateCheck:
    """Compare two priors on the intercept and slope of gyro minus input yaw rate."""
    def __init__(self,prior):
        self.center=np.array(prior["mean"])
        self.noise=prior["variance"]
        self.precision=np.linalg.inv(np.array([prior["narrow"],prior["wide"]]))
        self.logdet=np.linalg.slogdet(self.precision)[1]
        self.matrix=np.zeros((2,2))
        self.vector=np.zeros(2)
    def advance(self,dt,diff,turn):
        x=np.array([1.,np.rad2deg(turn)/dt])
        y=np.rad2deg(diff)/dt-x@self.center
        self.matrix+=np.outer(x,x)/self.noise
        self.vector+=x*y/self.noise
        info=self.precision+self.matrix
        state=np.einsum("ijk,k->ij",np.linalg.inv(info),self.vector)
        score=.5*(self.logdet-np.linalg.slogdet(info)[1]+state@self.vector)
        return np.exp(score[0]-np.logaddexp(*score))
def parameters():
    return json.loads(Path(__file__).with_name('model.json').read_text())

class Filter:
    def __init__(self,source='base',mode='full',model=None):
        data=model or parameters()
        self.bias=Discrepancy(data[source],data[source]['reference'])
        self.check=RateCheck(data['prior'])
        self.memory=AccumulatedError(data['prior'])
        self.both=Conditional(data["both"])
        self.blind=Conditional(data["blind"])
        self.mode=mode
        self.last_prob=0.
    def advance(self,dt,diff,turn,visual,speed,pre_diff):
        moving=speed>=.5
        raw=effect=p=k=q=0.
        if moving:
            q=self.check.advance(dt,diff,turn)
            if np.isfinite(visual):
                raw,p,k=self.bias.advance(dt,diff,turn,visual)
                self.last_prob=p
            elif self.mode.startswith(('carry','residual','joint')):
                p=self.last_prob
                raw=p*(diff+self.bias.c*turn)
            if self.mode in ('control','carry_control'):
                raw=p*(diff+self.bias.c*turn)
            if self.mode.startswith('joint'):
                x=pre_diff+self.bias.c*turn
                offset=self.both(x,visual-self.bias.c*turn) if np.isfinite(visual) and self.mode!='joint_control' else self.blind(x)
                raw=p*(diff+self.bias.c*turn+offset)
            raw*=q
            effect=p*q
        residual=diff+self.bias.c*turn
        if self.mode in ('residual','joint_residual') and effect>0.:
            residual=raw/effect
        b=self.memory.advance(dt,turn,residual,effect,moving)
        return raw-(0 if self.mode=='unfiltered' else b),effect,p,q,k

def sequence(z,source,mode='full'):
    step=Filter(source,mode);logs=np.zeros((len(z['dt']),5))
    for i,dt in enumerate(z['dt']):
        if z['good'][i]:
            logs[i]=step.advance(dt,z['diff'][i],z['turn'][i],z[source][i],z['speed'][i],z['pre_diff'][i])
    return logs

def twist(rotation,axis):
    q=rotation.as_quat()
    return (2*np.arctan2(q[:3]@axis,q[3])+np.pi)%(2*np.pi)-np.pi


class KLTHeading:
    """One instance per continuous segment. Consume original TWIG poses, without feedback.

    Inputs are the pose after gravity alignment [t,x,y,z,qx,qy,qz,qw], the XYZ
    from before tilt correction, the raw IMU and existing bidirectional KLT
    increments (body rotation vectors in radians, not camera frame), and
    the two specific force integrals in the same world frame as pose.
    An unavailable increment is None or NaN. No feature extraction or matching.
    """
    def __init__(self, *, visual=True):
        self.filter=Filter('base','residual' if visual else 'carry_control')
        self.vertical=Vertical()
        self.delta=Rotation.identity()
        self.last=None
        self.info=None

    def advance(self,pose,pre_position,gyro_step,klt_step,impulse,second):
        t=pose[0]
        if self.last is not None and t<=self.last[0]:
            raise ValueError('Non-increasing pose time')
        p=pose[1:4]
        r=Rotation.from_quat(pose[4:])
        self.info=np.zeros(5)
        if self.last is None:
            self.position=p.copy()
        else:
            t0,p0,r0,pre0,up=self.last
            dt=t-t0
            self.position+=self.delta.apply(p-p0)
            if dt<1. and gyro_step is not None and np.isfinite(gyro_step).all():
                gyro=Rotation.from_rotvec(gyro_step)
                diff=twist(r0*gyro*r.inv(),up)
                turn=gyro.as_rotvec()@r0.inv().apply(up)
                visual=np.nan
                if klt_step is not None and np.isfinite(klt_step).all():
                    rot=Rotation.from_rotvec(klt_step)
                    visual=twist(r0*rot*gyro.inv()*r0.inv(),up)
                speed=np.linalg.norm(pre_position-pre0)/dt
                self.info=np.asarray(self.filter.advance(dt,diff,turn,visual,speed,None))
                self.delta=self.delta*Rotation.from_rotvec(up*self.info[0])
        axis=self.vertical.push(t,p,impulse,second)
        self.last=t,p.copy(),r,pre_position.copy(),axis
        return np.r_[t,self.position,(self.delta*r).as_quat()]
