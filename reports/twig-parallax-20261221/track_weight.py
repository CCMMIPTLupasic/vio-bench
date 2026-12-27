"""Experimental single-pair KLT angular estimate for TWIG (offline-validated, no GT input).
Pixel coordinates must be rectified. Caller supplies the upstream camera translation
as well as the raw gyro rotation, both mapping source to target camera coordinates.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from directional import fit

def motion_weights(source, target, inv_depth, intrinsic, gyro, translation, fb,
                   flow_sd=.6, disparity_sd=.3):
    """Return one multiplier per point and its signed along-motion residual, in pixels."""
    if flow_sd<=0 or disparity_sd<0 or fb<=0:raise ValueError("Invalid intrinsics or noise model")
    f=np.diag(intrinsic)[:2]
    c=intrinsic[:2,2]
    X=np.column_stack(((source-c)/f,np.ones(len(source))))@gyro.T
    y=(target-c)/f
    direction=f*(translation[:2]-y*translation[2])
    err=f*(X[:,:2]-X[:,2:]*y)+direction*inv_depth[:,None]
    length=np.linalg.norm(direction,axis=1)
    along=np.sum(err*direction,axis=1)/np.maximum(length,1.e-10)
    expected=flow_sd**2+(disparity_sd*length/fb)**2
    excess=np.maximum(0.,along**2-expected)
    return flow_sd**2/(flow_sd**2+excess),along

def estimate_pair(tracks, K, C, gyro, forward_translation, reverse_translation, fb,
                  original=None):
    """Bidirectional estimator. C maps camera vectors to the IMU body frame.
    tracks = (forward rows, reverse rows), with columns u0,v0,u1,v1,inverse depth.
    Returns (body rotation vector, used_new_fit); supply original for a fallback.
    """
    estimates=[]
    for i,(p,U,T) in enumerate(zip(tracks,[gyro,gyro.T],[forward_translation,reverse_translation])):
        w,_=motion_weights(p[:,:2],p[:,2:4],p[:,4],K,U,T,fb)
        x=fit(p[:,:2],p[:,2:4],p[:,4]*fb,K,U,mode='softpoint',excess=.6**2*(1./w-1.))
        if x is None:return original,False
        rel=Rotation.from_rotvec(x)*Rotation.from_matrix(U)
        estimates.append(C*(rel if i else rel.inv())*C.inv())
    a,b=estimates
    return (a*Rotation.from_rotvec(.5*(a.inv()*b).as_rotvec())).as_rotvec(),True
