"""Metric, CPU IMU preintegration for the opt-in LEAP visual-inertial backend.

Piecewise midpoint measurements, start-of-substep orientation (first-order
manifold integration). Noise densities use SI / sqrt(Hz); bias walks use SI
per sqrt(s). Error order: right rotation, initial-frame position/velocity,
accelerometer bias, gyro bias. No extrapolation, sample dropping or GT input.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.transform import Rotation
from imu_factor_reference import BodyState, PreintegratedIMU, residual


def hat(x):
    a,b,c=x
    return np.array([[0.,-c,b],[c,0.,-a],[-b,a,0.]])


def exp(x):
    return Rotation.from_rotvec(x).as_matrix()


def right_jacobian(x):
    theta=np.linalg.norm(x);H=hat(x)
    if theta<1e-5:return np.eye(3)-.5*H+H@H/6
    return np.eye(3)-(1-np.cos(theta))/theta**2*H+(theta-np.sin(theta))/theta**3*H@H


def inverse_right_jacobian(x):
    theta=np.linalg.norm(x);H=hat(x)
    a=1/12+theta**2/720 if theta<1e-4 else (1-.5*theta/np.tan(.5*theta))/theta**2
    return np.eye(3)+.5*H+a*H@H


@dataclass(frozen=True)
class IMUNoise:
    accel_density:float
    gyro_density:float
    accel_bias_walk:float
    gyro_bias_walk:float

    def __post_init__(self):
        if not all(np.isfinite(x) and x>0 for x in self.__dict__.values()):
            raise ValueError('All four calibrated noise densities must be positive')


class IMUStream:
    def __init__(self,times,gyro,accel,noise,max_gap_s,time_offset_s=0.):
        self.t=np.asarray(times,dtype=float)+float(time_offset_s)
        self.gyro=np.asarray(gyro,dtype=float);self.accel=np.asarray(accel,dtype=float)
        if (self.t.ndim!=1 or len(self.t)<2 or self.gyro.shape!=(len(self.t),3) or self.accel.shape!=self.gyro.shape
                or not all(np.isfinite(x).all() for x in (self.t,self.gyro,self.accel))
                or not np.all(np.diff(self.t)>0)):
            raise ValueError('IMU requires finite, strictly increasing timestamps and Nx3 samples')
        if not np.isfinite(max_gap_s) or max_gap_s<=0:raise ValueError('Positive max_gap_s required')
        if not np.isfinite(time_offset_s):raise ValueError('Finite IMU-to-camera time offset required')
        self.noise=noise;self.max_gap_s=float(max_gap_s)

    def segments(self,start,end):
        if not np.isfinite([start,end]).all() or end<=start:raise ValueError('Invalid camera interval')
        if start<self.t[0] or end>self.t[-1]:raise ValueError('IMU does not bracket camera interval; extrapolation prohibited')
        lo=max(np.searchsorted(self.t,start,side='right')-1,0)
        hi=min(np.searchsorted(self.t,end,side='left'),len(self.t)-1)
        if np.any(np.diff(self.t[lo:hi+1])>self.max_gap_s*(1+1e-9)):
            raise ValueError('IMU gap exceeds configured maximum')
        knots=np.r_[start,self.t[(self.t>start)&(self.t<end)],end]
        # Interpolate endpoints, then average endpoints of each subinterval.
        w=np.column_stack([np.interp(knots,self.t,self.gyro[:,k]) for k in range(3)])
        a=np.column_stack([np.interp(knots,self.t,self.accel[:,k]) for k in range(3)])
        return np.diff(knots),.5*(w[:-1]+w[1:]),.5*(a[:-1]+a[1:])

    def integrate(self,start,end,bias):
        bias=np.asarray(bias,dtype=float)
        if bias.shape!=(6,) or not np.isfinite(bias).all():raise ValueError('bias must be [ba,bg] in SI units')
        steps,ws,fs=self.segments(start,end)
        R=np.eye(3);p=np.zeros(3);v=np.zeros(3);P=np.zeros((15,15));J=np.zeros((9,6))
        for dt,w,f in zip(steps,ws,fs):
            phi=(w-bias[3:])*dt;f=f-bias[:3];D=exp(phi);Jr=right_jacobian(phi)
            A=np.eye(15);A[:3,:3]=D.T;A[:3,12:]=-Jr*dt
            A[3:6,:3]=-.5*R@hat(f)*dt**2;A[3:6,6:9]=np.eye(3)*dt;A[3:6,9:12]=-.5*R*dt**2
            A[6:9,:3]=-R@hat(f)*dt;A[6:9,9:12]=-R*dt
            N=np.zeros((15,15));qa=self.noise.accel_density**2;qw=self.noise.gyro_density**2
            N[:3,:3]=qw*dt*(Jr@Jr.T)
            # Integrated continuous white acceleration: full p-v cross covariance.
            N[3:6,3:6]=np.eye(3)*qa*dt**3/3
            N[3:6,6:9]=N[6:9,3:6]=np.eye(3)*qa*dt**2/2
            N[6:9,6:9]=np.eye(3)*qa*dt
            N[9:12,9:12]=np.eye(3)*self.noise.accel_bias_walk**2*dt
            N[12:,12:]=np.eye(3)*self.noise.gyro_bias_walk**2*dt
            J=A[:9,:9]@J+A[:9,9:]
            P=A@P@A.T+N
            p+=v*dt+.5*(R@f)*dt**2;v+=R@f*dt;R=R@D
        return PreintegratedIMU(end-start,R,p,v,bias.copy(),J,.5*(P+P.T))

    def integrate_many(self,starts,ends,biases):
        """Exactly the scalar recurrence, vectorized across independent edges.

        Each edge keeps its own raw sample boundaries and bias. Padding uses
        zero-duration steps; no IMU sample, covariance term or bias derivative
        is discarded. The scalar implementation remains the reference.
        """
        starts=np.asarray(starts,dtype=float);ends=np.asarray(ends,dtype=float);biases=np.asarray(biases,dtype=float)
        B=len(starts)
        if starts.shape!=(B,) or ends.shape!=(B,) or biases.shape!=(B,6) or not np.isfinite(biases).all():raise ValueError('Invalid preintegration batch')
        if not B:return []
        segments=[self.segments(a,b) for a,b in zip(starts,ends)];K=max(len(x[0]) for x in segments)
        steps=np.zeros((K,B));ws=np.zeros((K,B,3));fs=np.zeros_like(ws)
        for i,(dt,w,f) in enumerate(segments):steps[:len(dt),i]=dt;ws[:len(dt),i]=w;fs[:len(dt),i]=f
        I3=np.eye(3);I15=np.eye(15);R=np.tile(I3,(B,1,1));p=np.zeros((B,3));v=p.copy()
        P=np.zeros((B,15,15));J=np.zeros((B,9,6))
        qa=self.noise.accel_density**2;qw=self.noise.gyro_density**2
        def hats(x):
            H=np.zeros((B,3,3));H[:,0,1]=-x[:,2];H[:,0,2]=x[:,1];H[:,1,0]=x[:,2]
            H[:,1,2]=-x[:,0];H[:,2,0]=-x[:,1];H[:,2,1]=x[:,0];return H
        for dt,w,f in zip(steps,ws,fs):
            dtm=dt[:,None,None];phi=(w-biases[:,3:])*dt[:,None];f=f-biases[:,:3]
            D=Rotation.from_rotvec(phi).as_matrix();H=hats(phi);theta=np.linalg.norm(phi,axis=1);safe=np.maximum(theta,1e-8)
            a=np.where(theta<1e-5,.5,(1-np.cos(theta))/safe**2)
            b=np.where(theta<1e-5,1/6,(theta-np.sin(theta))/safe**3)
            Jr=I3-a[:,None,None]*H+b[:,None,None]*(H@H)
            A=np.tile(I15,(B,1,1));A[:,:3,:3]=D.transpose(0,2,1);A[:,:3,12:]=-Jr*dtm
            A[:,3:6,:3]=-.5*(R@hats(f))*dtm**2;A[:,3:6,6:9]=I3*dtm;A[:,3:6,9:12]=-.5*R*dtm**2
            A[:,6:9,:3]=-(R@hats(f))*dtm;A[:,6:9,9:12]=-R*dtm
            N=np.zeros_like(P);N[:,:3,:3]=qw*dtm*(Jr@Jr.transpose(0,2,1))
            N[:,3:6,3:6]=I3*qa*dtm**3/3;N[:,3:6,6:9]=I3*qa*dtm**2/2;N[:,6:9,3:6]=I3*qa*dtm**2/2
            N[:,6:9,6:9]=I3*qa*dtm;N[:,9:12,9:12]=I3*self.noise.accel_bias_walk**2*dtm
            N[:,12:,12:]=I3*self.noise.gyro_bias_walk**2*dtm
            J=A[:,:9,:9]@J+A[:,:9,9:];P=A@P@A.transpose(0,2,1)+N
            force=(R@f[:,:,None])[:,:,0];p+=v*dt[:,None]+.5*force*dt[:,None]**2;v+=force*dt[:,None];R=R@D
        P=.5*(P+P.transpose(0,2,1))
        return [PreintegratedIMU(ends[i]-starts[i],R[i],p[i],v[i],biases[i].copy(),J[i],P[i]) for i in range(B)]


def factor_linearization(first,second,gravity,m):
    """Whitened residual and analytic J for body-right [rot,trans,v,ba,bg], g.

    Reintegration at current first.bias is used by the joint backend, while the
    nonzero bias-correction derivative remains essential to the normal system.
    """
    r=residual(first,second,gravity,m,whiten=False);dt=m.dt
    c=m.bias_jacobian@(first.bias-m.bias_reference);dR=m.delta_R@exp(c[:3])
    Ji=np.zeros((15,15));Jj=np.zeros((15,15));Jg=np.zeros((15,3))
    Jli=inverse_right_jacobian(-r[:3]);Jri=inverse_right_jacobian(r[:3])
    Ji[:3,:3]=-Jli@dR.T;Jj[:3,:3]=Jri
    q=first.R.T@(second.p-first.p-first.v*dt-.5*gravity*dt**2)
    qv=first.R.T@(second.v-first.v-gravity*dt)
    Ji[3:6,:3]=hat(q);Ji[3:6,3:6]=-np.eye(3);Jj[3:6,3:6]=first.R.T@second.R
    Ji[3:6,6:9]=-first.R.T*dt
    Ji[6:9,:3]=hat(qv);Ji[6:9,6:9]=-first.R.T;Jj[6:9,6:9]=first.R.T
    Ji[:3,9:]=-Jli@right_jacobian(c[:3])@m.bias_jacobian[:3]
    Ji[3:9,9:]=-m.bias_jacobian[3:9]
    Ji[9:,9:]=-np.eye(6);Jj[9:,9:]=np.eye(6)
    Jg[3:6]=-.5*first.R.T*dt**2;Jg[6:9]=-first.R.T*dt
    stacked=np.column_stack((r,Ji,Jj,Jg))
    white=solve_triangular(m.cholesky,stacked,lower=True,check_finite=False)
    return white[:,0],white[:,1:16],white[:,16:31],white[:,31:34]
