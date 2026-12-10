"""Causal piecewise-constant body gyro integration and scalar projected heading."""
import numpy as np
from scipy.spatial.transform import Rotation


def wrap(x):return np.arctan2(np.sin(x),np.cos(x))


def heading(R,up,forward):
    n=np.asarray(up,float);f=np.asarray(forward,float);v=np.asarray(R)@f
    v=v-n*(v@n)
    if np.linalg.norm(v)<.1:raise ValueError('Degenerate heading projection')
    base=np.array([1.,0,0]) if abs(n[0])<.9 else np.array([0.,1,0])
    e1=base-n*(base@n);e1/=np.linalg.norm(e1);e2=np.cross(n,e1)
    return np.arctan2(e2@v,e1@v)


def heading_residual(Rwc_i,Rwc_j,delta_body,Rbc,up,forward):
    Ri=np.asarray(Rwc_i)@np.asarray(Rbc).T;Rj=np.asarray(Rwc_j)@np.asarray(Rbc).T
    return wrap(heading(Rj,up,forward)-heading(Ri@delta_body,up,forward))


class Gyro:
    def __init__(self,times,rates,max_gap,offset=0.):
        self.times=np.asarray(times,float)+float(offset);self.rates=np.asarray(rates,float);self.max_gap=float(max_gap)
        if self.times.ndim!=1 or len(self.times)<2 or self.rates.shape!=(len(self.times),3) or not np.isfinite(self.times).all() or not np.isfinite(self.rates).all() or not (np.diff(self.times)>0).all() or not np.isfinite(self.max_gap) or self.max_gap<=0:raise ValueError('Invalid gyro stream')

    def samples(self,a,b):
        if not np.isfinite([a,b]).all() or b<=a or a<self.times[0]:raise ValueError('Uncovered gyro interval')
        knots=np.r_[a,self.times[(self.times>a)&(self.times<b)],b]
        ids=np.searchsorted(self.times,knots[:-1],side='right')-1
        if np.any(ids<0) or np.any(knots[1:]-self.times[ids]>self.max_gap+1e-9):raise ValueError('Gyro dropout or uncovered endpoint')
        return np.diff(knots),self.rates[ids],float(self.times[ids].max())

    def integrate(self,a,b,bias,gain):
        if not np.isfinite(gain) or gain<=-.9 or np.asarray(bias).shape!=(3,) or not np.isfinite(bias).all():raise ValueError('Invalid gyro calibration')
        dt,w,latest=self.samples(a,b);delta=np.eye(3)
        for mat in Rotation.from_rotvec((w-np.asarray(bias))/(1+gain)*dt[:,None]).as_matrix():delta=delta@mat
        return delta,latest


def heading_noise_variance(Rwc,delta,Rbc,up,forward,density,floor,dt):
    predicted=Rwc@Rbc.T@delta;J=[];eps=1e-6
    for axis in np.eye(3):
        plus=heading(predicted@Rotation.from_rotvec(axis*eps).as_matrix(),up,forward)
        minus=heading(predicted@Rotation.from_rotvec(-axis*eps).as_matrix(),up,forward)
        J.append(wrap(plus-minus)/(2*eps))
    return float(np.sum(np.square(J))*(density**2*dt+floor**2))
