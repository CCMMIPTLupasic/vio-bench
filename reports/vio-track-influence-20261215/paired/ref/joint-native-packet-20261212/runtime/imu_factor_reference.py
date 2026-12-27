"""CPU residual contract shared by the joint visual-inertial backend.

Raw integration and BA coupling live in imu_preintegration.py / joint_imu.py.
The caller must supply preintegrals, bias Jacobians and full covariance from
a validated preintegrator. Ordering is [rotation, position, velocity, ba, bg].
Camera poses in LEAP are T_cw; convert them to IMU/body T_wb before using this
reference. All positions, velocities and extrinsic translations are metric.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


def array(value,shape):
    x=np.asarray(value,dtype=float)
    if x.shape!=shape or not np.isfinite(x).all():raise ValueError(f'Expected finite shape{shape}')
    return x


def rotation(value):
    x=array(value,(3,3))
    if not np.allclose(x.T@x,np.eye(3),atol=1e-7) or np.linalg.det(x)<0:raise ValueError('Invalid SO3 rotation')
    return x


@dataclass
class BodyState:
    R:np.ndarray
    p:np.ndarray
    v:np.ndarray
    bias:np.ndarray  # [accelerometer bias m/s2, gyro bias rad/s]

    def __post_init__(self):
        self.R=rotation(self.R);self.p=array(self.p,(3,));self.v=array(self.v,(3,));self.bias=array(self.bias,(6,))


@dataclass
class PreintegratedIMU:
    dt:float
    delta_R:np.ndarray
    delta_p:np.ndarray
    delta_v:np.ndarray
    bias_reference:np.ndarray
    bias_jacobian:np.ndarray  #9x6: [dtheta,dposition,dvelocity] vs [dba,dbg]
    covariance:np.ndarray     #15x15: [rotation,position,velocity,ba,bg]

    def __post_init__(self):
        if not np.isfinite(self.dt) or self.dt<=0:raise ValueError('Positive integration duration required')
        self.delta_R=rotation(self.delta_R);self.delta_p=array(self.delta_p,(3,));self.delta_v=array(self.delta_v,(3,))
        self.bias_reference=array(self.bias_reference,(6,));self.bias_jacobian=array(self.bias_jacobian,(9,6))
        self.covariance=array(self.covariance,(15,15))
        if not np.allclose(self.covariance,self.covariance.T,atol=1e-10):raise ValueError('Asymmetric covariance')
        self.cholesky=np.linalg.cholesky(self.covariance)


def residual(first,second,gravity,measurement,whiten=True):
    """15D first-order bias-corrected IMU and bias-walk residual.

    Covariance/Jacobians must use this exact residual convention. In particular,
    a covariance from a different NavState local-coordinate convention is not
    automatically interchangeable. Large bias updates require reintegration.
    """
    g=array(gravity,(3,));m=measurement;dt=m.dt
    correction=m.bias_jacobian@(first.bias-m.bias_reference)
    dR=m.delta_R@Rotation.from_rotvec(correction[:3]).as_matrix()
    dp=m.delta_p+correction[3:6];dv=m.delta_v+correction[6:9]
    rR=Rotation.from_matrix(dR.T@first.R.T@second.R).as_rotvec()
    rp=first.R.T@(second.p-first.p-first.v*dt-.5*g*dt*dt)-dp
    rv=first.R.T@(second.v-first.v-g*dt)-dv
    r=np.r_[rR,rp,rv,second.bias-first.bias]
    return np.linalg.solve(m.cholesky,r) if whiten else r


def body_pose_from_camera(T_cw,T_cb):
    """Metric T_wb = inverse(T_cw) @ T_cb; never scale the extrinsic arm."""
    return np.linalg.inv(array(T_cw,(4,4)))@array(T_cb,(4,4))


def camera_left_to_body_right_jacobian(T_cb):
    """Body-right [rotation,translation] vs camera-left [translation,rotation].

    T_wb'=T_wb Exp(-Ad(T_bc) delta_camera); only extrinsics enter this
    differential. This is a pose-local-coordinate bridge, not the full IMU
    Jacobian; the latter still comes from the validated factor implementation.
    """
    Tbc=np.linalg.inv(array(T_cb,(4,4)));R=Tbc[:3,:3];x,y,z=Tbc[:3,3]
    skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    adjoint=np.block([[R,skew@R],[np.zeros((3,3)),R]])
    reorder=np.block([[np.zeros((3,3)),np.eye(3)],[np.eye(3),np.zeros((3,3))]])
    return -reorder@adjoint
