"""Approximate conditional residual of a selected track along the motion direction."""
import numpy as np
from scipy.special import log_ndtr,ndtri_exp
from . import joint_packet as jp
from .latent import _linearize,latent_step
from scipy.spatial.transform import Rotation


def margin(used,rat,px,epi,noise):
    # For one selected observation all other measurements are fixed.
    # It had to beat the best eligible rejected point (limited to 20 px).
    ok=(rat>.3)&(rat<3.)&(epi<noise.cross_track_px)
    threshold=noise.parallax
    if noise.preferred_tracks and ok.sum()>noise.preferred_tracks:
        k=int(ok.sum())-noise.preferred_tracks-1
        threshold=max(threshold,min(20.,float(np.partition(px[ok],k)[k])))
    y=np.sqrt(np.maximum(0.,px[used]**2-epi[used]**2))
    lower=np.sqrt(np.maximum(0.,threshold**2-epi[used]**2))
    lower=np.maximum(lower,.3*y/rat[used])
    return np.maximum(y-lower,1.e-10)


def logmills(x):
    return -.5*x*x-.5*np.log(2*np.pi)-log_ndtr(x)


def adjust(e,gap,method):
    # e=(forecast-observed)/sigma; accepted if e < upper.
    upper=e+gap
    if method in ('raw','gauss'):
        return e,np.ones_like(e)
    if method=='moment':
        h=np.exp(logmills(upper))
        return e+h,np.maximum(1.-h*(upper+h),1.e-10)
    if method=='quantile':
        z=ndtri_exp(np.minimum(-1.e-15,log_ndtr(e)-log_ndtr(upper)))
        deriv=np.exp(logmills(e)-logmills(z))*(-np.expm1(np.minimum(0.,logmills(upper)-logmills(e))))
        return z,deriv
    raise ValueError(method)


def _fit(p, gyro, rows, joint, gain, fb, start, cov, gap, method, sd=.5):
    K, T, noise = joint.K, joint.T, joint.noise
    r, H = _linearize(p, rows, K, T, gain, fb, start)
    # Gyro and orientation priors follow the standard Observer packet model.
    R = Rotation.from_quat(p[:, 4:])
    innovation = (R[:-1] * (gyro[:-1].inv()*gyro[1:]) * R[1:].inv()).as_rotvec()
    innovation[0] += start
    G = np.zeros((2, 3, 17))
    G[0, :, :3] = np.eye(3)
    G[1, :, :3] = -np.eye(3)
    G[1, :, 3:6] = np.eye(3)
    G[:, :, 6:9] = R[:-1].as_matrix() * np.diff(p[:, 0])[:, None, None]
    G = G.reshape(-1, 17) / noise.gyro
    prior = G.T @ G + np.diag([noise.angle**-2]*6 + [noise.bias**-2]*3 + [0.]*8)
    prior[3:6, 3:6] += np.eye(3) * (noise.end_weight-1) / noise.angle**2
    prior[-2:, -2:] += np.linalg.inv(cov)
    rhs = G.T @ (innovation.ravel() / noise.gyro)

    # Local disparity noise (0.5 px) acts along the displacement derivative.
    u = H[:, :, 15]
    # Locally project the noisy stereo sample onto the fitted image-motion relation.
    # An unobserved positive correction h to disparity changes r to r - u*h.
    # Evaluate motion derivatives at this latent depth. Keep r at the measurement.
    hstar = latent_step(u,r,sd,noise.pixel)
    projected = rows.copy()
    projected[:,6] = np.maximum(1.e-10, rows[:,6]+hstar/fb)
    _,latent_H = _linearize(p,projected,K,T,gain,fb,start)
    H[:,:,:15] = latent_H[:,:,:15]
    a=np.linalg.norm(u,axis=1)
    # The derivative with respect to the scale points along the actual selection axis.
    direction=jp._vision(p,rows,K,T,gain)[2]
    direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1.e-12)
    tangent=np.column_stack([-direction[:,1],direction[:,0]])
    sigma=np.hypot(noise.pixel,a*sd)
    scale=np.stack([direction/sigma[:,None],tangent/noise.pixel],axis=1)
    J=scale@H
    residual=(scale@r[:,:,None])[:,:,0]
    distance=gap*sigma/noise.pixel**2
    constant=jp._ray_weights(rows,K,noise.ray_power)*min(1.,noise.max_tracks/len(rows))
    x=np.zeros(17)
    for _ in range(5):
        e=residual+J@x
        if not np.isfinite(e).all() or np.max(np.abs(e))>1.e4:
            raise np.linalg.LinAlgError("Conditional update outside numerical range")
        f,g=adjust(e[:,0],distance,method)
        if method in ('gauss','moment'):
            # Gaussian conditional score and its local curvature.
            score=e.copy()
            score[:,0]=f
            scaled=J.copy()
            scaled[:,0]*=g[:,None]
            w=constant
            ht=J.reshape(-1,17).T*np.repeat(w,2)
            grad=np.einsum('ij,j->i',ht,score.ravel())
            normal=prior+np.einsum('ij,jk->ik',ht,scaled.reshape(-1,17))
        else:
            e[:,0]=f
            h=J.copy()
            h[:,0]*=g[:,None]
            h=h.reshape(-1,17)
            w=constant/(1.+np.sum(e*e,axis=1))
            ht=h.T*np.repeat(w,2)
            grad=np.einsum('ij,j->i',ht,e.ravel())
            normal=prior+np.einsum('ij,jk->ik',ht,h)
        if not np.isfinite(normal).all() or np.linalg.cond(normal)>1.e12:
            raise np.linalg.LinAlgError("Degenerate conditional system")
        x+=np.linalg.solve(normal,rhs-prior@x-grad)
    return x[-2:],np.linalg.inv(normal)[-2:,-2:]


def solve_motion(r,H,prior,rhs,weights,A,noise,gap,method,normal_out):
    """Update angles, gyro residual, scale. No persistent disparity state."""
    direction=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1.e-12)
    tangent=np.column_stack([-direction[:,1],direction[:,0]])
    scale=np.stack([direction,tangent],axis=1)/noise.pixel
    J=scale@H
    residual=(scale@r[:,:,None])[:,:,0]
    distance=gap/noise.pixel
    constant=weights*min(1.,noise.max_tracks/len(r))
    x=np.zeros(10)
    for _ in range(5):
        e=residual+J@x
        if not np.isfinite(e).all() or np.max(np.abs(e))>1.e4:
            raise np.linalg.LinAlgError("Conditional update outside numerical range")
        f,g=adjust(e[:,0],distance,method)
        e[:,0]=f
        if method in ('moment','gauss'):
            scaled=J.copy()
            scaled[:,0]*=g[:,None]
            ht=J.reshape(-1,10).T*np.repeat(constant,2)
            normal=prior+np.einsum('ij,jk->ik',ht,scaled.reshape(-1,10))
        else:
            h=J.copy()
            h[:,0]*=g[:,None]
            h=h.reshape(-1,10)
            w=constant/(1.+np.sum(e*e,axis=1))
            ht=h.T*np.repeat(w,2)
            normal=prior+np.einsum('ij,jk->ik',ht,h)
        grad=np.einsum('ij,j->i',ht,e.ravel())
        if not np.isfinite(normal).all() or np.linalg.cond(normal)>1.e12:
            raise np.linalg.LinAlgError("Degenerate conditional system")
        x+=np.linalg.solve(normal,rhs-prior@x-grad)
    normal_out[:]=normal
    return x
