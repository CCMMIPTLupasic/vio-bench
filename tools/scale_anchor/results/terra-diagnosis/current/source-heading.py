"""Causal gyro reorientation of streaming visual relative steps; no GT/accel."""
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation


def midpoint(a,b):
    return a*Rotation.from_rotvec(.5*(a.inv()*b).as_rotvec())


def transform(r,p):
    T=np.eye(4);T[:3,:3]=r.as_matrix();T[:3,3]=p;return T


class OnlineHeading:
    """Each returned pose is final at emission; no subsequent history rewrite.

    First4s are a declared initialization interval, not retrospective outputs.
    Only timestamp<=current camera samples are accepted for an update. A
    stationary visual startup permits mean gyro bias; otherwise zero is used
    and explicitly marked uncalibrated. The active gyro buffer is bounded.
    """
    def __init__(self,start_time,T_imu_camera,up_imu,*,warmup_s=4.,max_gap_s=.05):
        self.start=float(start_time);self.warmup=float(warmup_s);self.max_gap=float(max_gap_s)
        self.ic=np.asarray(T_imu_camera,float);self.up_imu=np.asarray(up_imu,float)
        self.up_imu/=np.linalg.norm(self.up_imu)
        self.forward=self.ic[:3,2]
        self.samples=deque();self.latest_imu=-np.inf;self.last_frame=-np.inf
        self.count=0;self.sum=np.zeros(3);self.bias=None;self.bias_source=None
        self.r0=None;self.low=None;self.high=None;self.max_initial_rotation=0.
        self.gr=None;self.hprev=None;self.pheading=None;self.pfull=None;self.output_t=None
        self.previous_emitted_visual = None
        self.peak_buffer_samples=0

    def push_imu(self,t,omega):
        t=float(t);w=np.asarray(omega,float)
        if t<=self.latest_imu or w.shape!=(3,) or not np.isfinite(w).all():
            raise ValueError('IMU timestamps must increase; finite gyro rad/s required')
        self.latest_imu=t;self.samples.append((t,w.copy()))
        if self.start<=t<self.start+self.warmup:self.count+=1;self.sum+=w
        # Retain one sample preceding the last emitted/current frame, not history.
        cutoff=self.output_t if self.output_t is not None else self.last_frame
        while len(self.samples)>1 and self.samples[1][0]<=cutoff:self.samples.popleft()
        self.peak_buffer_samples=max(self.peak_buffer_samples,len(self.samples))

    def update(self,t,previous_visual_T,current_visual_T):
        t=float(t);T=np.asarray(current_visual_T,float)
        if t<=self.last_frame or self.latest_imu>t+1e-9:
            raise ValueError('Causality violation: nonmonotonic camera or future IMU input')
        if T.shape!=(4,4) or not np.isfinite(T).all():raise ValueError('Invalid visual pose')
        self.last_frame=t;r=Rotation.from_matrix(T[:3,:3]);p=T[:3,3]
        if self.r0 is None:
            self.r0=r;self.up=r.apply(self.up_imu);self.low=p.copy();self.high=p.copy()
        if t<=self.start+self.warmup:
            self.low=np.minimum(self.low,p);self.high=np.maximum(self.high,p)
            self.max_initial_rotation=max(self.max_initial_rotation,float((self.r0.inv()*r).magnitude()))
        if t<self.start+self.warmup:return None
        if self.gr is None:
            if self.count<10:raise ValueError('Insufficient past-only startup gyro samples')
            stationary=np.linalg.norm(self.high-self.low)<.02 and self.max_initial_rotation<np.deg2rad(.5)
            self.bias=self.sum/self.count if stationary else np.zeros(3)
            self.bias_source='first4s_stationary' if stationary else 'zero_uncalibrated_startup_moving'
            self.gr=r;self.hprev=r;self.pheading=p.copy();self.pfull=p.copy();self.output_t=t
            return self._result(t,T,r)
        data=list(self.samples)
        if not data or data[0][0]>self.output_t or t-data[-1][0]>self.max_gap:
            raise ValueError('Gyro does not causally cover current interval')
        ts=np.array([x[0] for x in data]);ws=np.array([x[1] for x in data])
        knots=np.r_[self.output_t,ts[(ts>self.output_t)&(ts<t)],t]
        ids=np.searchsorted(ts,knots[:-1],side='right')-1
        if np.any(knots[1:]-ts[ids]>self.max_gap):raise ValueError('Gyro dropout')
        for width,i in zip(np.diff(knots),ids):
            self.gr=self.gr*Rotation.from_rotvec((ws[i]-self.bias)*width)
        v=r.apply(self.forward);g=self.gr.apply(self.forward)
        v-=self.up*(v@self.up);g-=self.up*(g@self.up)
        if min(np.linalg.norm(v),np.linalg.norm(g))<.5:raise ValueError('Degenerate heading projection')
        angle=np.arctan2(np.cross(v,g)@self.up,v@g)
        heading=Rotation.from_rotvec(angle*self.up)*r
        # BA may revise its preceding pose while processing the current camera.
        # The already emitted visual pose defines the displacement we reorient.
        prev = self.previous_emitted_visual
        rp = Rotation.from_matrix(prev[:3, :3])
        local=midpoint(rp,r).inv().apply(p-prev[:3,3])
        self.pheading+=midpoint(self.hprev,heading).apply(local)
        # The previous full-gyro orientation is retained independently.
        self.pfull+=midpoint(self.gprev,self.gr).apply(local)
        self.hprev=heading;self.output_t=t
        return self._result(t,T,heading)

    def _result(self,t,T,heading):
        self.previous_emitted_visual = T.copy()
        self.gprev=self.gr
        return dict(t=t,visual=T.copy(),heading=transform(heading,self.pheading),
                    full_gyro=transform(self.gr,self.pfull),bias_source=self.bias_source,
                    latest_imu_used=self.latest_imu,warmup_s=self.warmup)
