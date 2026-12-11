"""Physical covariance and bias-transition mechanisms; no learned weights.

Visual covariance is a first-order inverse-depth propagation, not MAC-VO's
depth-product moment formula. Gyro covariance is right-local measurement noise;
bias uncertainty remains in the joint state and must not be added here again.
"""
import numpy as np
from scipy import linalg
from scipy.spatial.transform import Rotation


def spd(C,shape,label):
    C=np.asarray(C,float)
    if C.shape!=shape or not np.isfinite(C).all() or not np.allclose(C,np.swapaxes(C,-1,-2),rtol=1e-7,atol=1e-15) or np.any(np.linalg.eigvalsh(C)<=0):
        raise ValueError('SPD '+label+' required')
    return C


def backproject_covariance(K,uv,rho,pixel_covariance,rho_variance,gradient):
    K=np.asarray(K,float);uv=np.asarray(uv,float);gradient=np.asarray(gradient,float)
    if K.shape!=(3,3) or uv.shape!=(2,) or gradient.shape!=(2,) or not np.isfinite(np.r_[K.ravel(),uv,rho,rho_variance,gradient]).all() or rho<=0 or rho_variance<=0 or K[0,0]<=0 or K[1,1]<=0:
        raise ValueError('Finite pinhole observation and positive variance required')
    if not np.allclose(K,[[K[0,0],0,K[0,2]],[0,K[1,1],K[1,2]],[0,0,1]]):raise ValueError('Zero-skew pinhole required')
    C=spd(pixel_covariance,(2,2),'pixel covariance');ray=np.r_[(uv-K[:2,2])/np.diag(K)[:2],1.]
    J=np.array([[1/(K[0,0]*rho),0,-ray[0]/rho**2],[0,1/(K[1,1]*rho),-ray[1]/rho**2],[0,0,-1/rho**2]])
    # Equivalent to whitening rho residual conditional on pixel error:
    # [ru, r_rho - gradient @ ru]. No independent second depth measurement.
    S=np.zeros((3,3));S[:2,:2]=C;S[:2,2]=C@gradient;S[2,:2]=S[:2,2];S[2,2]=rho_variance+gradient@C@gradient
    covariance=np.einsum('ij,jk,lk->il',J,S,J)
    return ray/rho,spd(covariance,(3,3),'metric covariance'),J


def affine_transition(A,c,Q,dt):
    A=np.asarray(A,float);c=np.asarray(c,float);Q=spd(Q,(3,3),'bias process density')
    if A.shape!=(3,3) or c.shape!=(3,) or not np.isfinite(np.r_[A.ravel(),c,dt]).all() or dt<=0:raise ValueError('Finite affine dynamics required')
    aug=np.zeros((4,4));aug[:3,:3]=A;aug[:3,3]=c;E=linalg.expm(aug*dt)
    V=np.zeros((6,6));V[:3,:3]=A;V[:3,3:]=Q;V[3:,3:]=-A.T;V=linalg.expm(V*dt)
    P=V[:3,3:]@E[:3,:3].T;P=.5*(P+P.T)
    if not np.isfinite(E).all():raise ValueError('Nonfinite dynamics transition')
    return E[:3,:3],E[:3,3],spd(P,(3,3),'discrete bias process covariance')


def rotation_residual(Rwc_i,Rwc_j,delta,Rbc):
    Ri=np.asarray(Rwc_i)@np.asarray(Rbc).T;Rj=np.asarray(Rwc_j)@np.asarray(Rbc).T
    return Rotation.from_matrix(np.asarray(delta).T@Ri.T@Rj).as_rotvec()


def right_jacobian(phi):
    theta=np.linalg.norm(phi);x,y,z=phi;S=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    a=.5-theta**2/24 if theta<1e-4 else (1-np.cos(theta))/theta**2
    b=1/6-theta**2/120 if theta<1e-4 else (theta-np.sin(theta))/theta**3
    return np.eye(3)-a*S+b*(S@S)


def rotation_preintegration(dt,rates,bias_start,bias_end,gain,Q):
    dt=np.asarray(dt,float);rates=np.asarray(rates,float);b0=np.asarray(bias_start,float);b1=np.asarray(bias_end,float)
    if dt.ndim!=1 or len(dt)==0 or rates.shape!=(len(dt),3) or b0.shape!=(3,) or b1.shape!=(3,) or not np.isfinite(np.r_[dt,rates.ravel(),b0,b1,gain]).all() or np.any(dt<=0) or gain<=-.9:
        raise ValueError('Finite covered rotation interval required')
    Q=np.broadcast_to(np.asarray(Q,float),(len(dt),3,3));spd(Q,Q.shape,'gyro measurement density')
    mid=(np.cumsum(dt)-.5*dt)/dt.sum();bias=b0+mid[:,None]*(b1-b0)
    phi=(rates-bias)*dt[:,None]/(1+gain);steps=Rotation.from_rotvec(phi).as_matrix();delta=np.eye(3);P=np.zeros((3,3))
    for step,p,q,d in zip(steps,phi,Q,dt):
        J=right_jacobian(p);P=step.T@P@step+(J@q@J.T)*d/(1+gain)**2;delta=delta@step
    return delta,.5*(P+P.T)


def smooth_bias_covariance(times,bias_sigma,rate_sigma,rate_walk,bias_walk):
    t=np.asarray(times,float)
    if t.ndim!=1 or len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or not np.isfinite([bias_sigma,rate_sigma,rate_walk,bias_walk]).all() or min(bias_sigma,rate_sigma,rate_walk,bias_walk)<=0:
        raise ValueError('Increasing times and positive process scales required')
    t=t-t[0];a=t[:,None];b=t[None,:];m=np.minimum(a,b)
    return bias_sigma**2+rate_sigma**2*a*b+rate_walk**2*(a*b*m-(a+b)*m**2/2+m**3/3)+bias_walk**2*m
