"""GT-free stereo ray depth in an unchanged left-image coordinate system.

A diagnostic bridge: original SGBM supplies (uL,vL),(uL-d,vL), while the two
rays are triangulated with an explicit relative camera calibration. Left
images/poses/intrinsics/tracks do not change. Horizontal-only SGBM matching
remains approximate when this calibration is not perfectly rectified.
"""
import numpy as np


def inverse_depth(left,right,K,T):
    """Hold the left ray fixed; minimize right pixel reprojection in rho.

    Initial algebraic solution followed by one-dimensional Gauss–Newton.
    Returns rho and positive-depth/finite masks; no GT and no fitted scale.
    """
    left=np.asarray(left,float);right=np.asarray(right,float);K=np.asarray(K,float);T=np.asarray(T,float)
    if left.ndim!=2 or left.shape[1]!=2 or right.shape!=left.shape:raise ValueError('Expected pairedNx2 pixels')
    finite=np.isfinite(left).all(1)&np.isfinite(right).all(1)
    l=np.where(np.isfinite(left),left,0.);r=np.where(np.isfinite(right),right,0.)
    ray=np.c_[(l[:,0]-K[0,2])/K[0,0],(l[:,1]-K[1,2])/K[1,1],np.ones(len(l))]
    A=ray@T[:3,:3].T;t=T[:3,3];obs=np.c_[(r[:,0]-K[0,2])/K[0,0],(r[:,1]-K[1,2])/K[1,1]]
    a=(A[:,:2]-obs*A[:,2:])*np.array([K[0,0],K[1,1]])
    b=(t[:2]-obs*t[2])*np.array([K[0,0],K[1,1]])
    denom=np.sum(b*b,axis=1);valid=finite&(denom>0);rho=np.divide(-np.sum(a*b,axis=1),denom,out=np.zeros(len(l)),where=denom>0)
    for _ in range(6):
        q=A+rho[:,None]*t;z=q[:,2];safe=np.where(abs(z)>1e-12,z,1.)
        proj=np.c_[K[0,0]*q[:,0]/safe+K[0,2],K[1,1]*q[:,1]/safe+K[1,2]]
        J=(t[:2]*safe[:,None]-q[:,:2]*t[2])*np.array([K[0,0],K[1,1]])/safe[:,None]**2
        H=np.sum(J*J,axis=1);step=np.divide(np.sum(J*(r-proj),axis=1),H,out=np.zeros(len(l)),where=H>0)
        valid&=(abs(z)>1e-12)&(H>0);rho+=step
    valid&=np.isfinite(rho)&(rho>0)&((A+rho[:,None]*t)[:,2]>0)
    return rho,valid


class RayCalibration:
    def __init__(self,payload):
        if payload.get('schema')!=1 or payload.get('reference')!='unchanged_left_rectified_pixels':raise ValueError('Wrong stereo ray schema/reference')
        self.payload=payload;self.K=np.asarray(payload['K'],float);self.T=np.asarray(payload['T_right_from_left'],float);self.raw_fB=float(payload['raw_fB'])
        if self.K.shape!=(3,3) or self.T.shape!=(4,4) or not np.isfinite(self.K).all() or not np.isfinite(self.T).all() or not np.isfinite(self.raw_fB) or self.raw_fB<=0:raise ValueError('Invalid stereo matrices')
        R=self.T[:3,:3]
        if not np.allclose(self.T[3],[0,0,0,1],atol=1e-9) or not np.allclose(R.T@R,np.eye(3),atol=1e-6) or np.linalg.det(R)<=0 or self.K[0,0]<=0 or self.K[1,1]<=0 or np.linalg.norm(self.T[:3,3])<=0:raise ValueError('Nonphysical stereo calibration')
        if not np.allclose(self.K[2],[0,0,1]) or self.K[0,1]!=0 or self.K[1,0]!=0:raise ValueError('Expected pinhole no-skew intrinsics')

    def apply(self,xy,raw_inverse_depth,raw_valid,variant='corrected'):
        if variant not in ('corrected','weights_gate_control'):raise ValueError('Unknown ray variant')
        xy=np.asarray(xy,float);raw=np.asarray(raw_inverse_depth,float);mask=np.asarray(raw_valid,bool)
        if raw.shape!=(len(xy),) or mask.shape!=raw.shape:raise ValueError('Depth mask shape mismatch')
        disparity=raw*self.raw_fB;right=xy.copy();right[:,0]-=disparity
        calibrated,valid=inverse_depth(xy,right,self.K,self.T)
        eps=1e-3;hi=right.copy();lo=right.copy();hi[:,0]-=eps;lo[:,0]+=eps
        rhi,_=inverse_depth(xy,hi,self.K,self.T);rlo,_=inverse_depth(xy,lo,self.K,self.T);jac=(rhi-rlo)/(2*eps)
        valid&=mask&np.isfinite(jac)&(jac>0)
        precision_ratio=np.divide(1.,(self.raw_fB*jac)**2,out=np.ones_like(raw),where=np.isfinite(jac)&(jac>0))
        valid&=np.isfinite(precision_ratio)&(precision_ratio>0)
        chosen=calibrated if variant=='corrected' else raw
        chosen=np.where(valid,chosen,0.);precision_ratio=np.where(valid,precision_ratio,0.)
        depth_ratio=np.divide(raw,calibrated,out=np.zeros_like(raw),where=valid)
        stats=dict(raw_candidates=int(mask.sum()),common_valid=int(valid.sum()),removed_nonphysical=int(np.sum(mask&~valid)),
            depth_ratio_median=float(np.median(depth_ratio[valid])) if valid.any() else None,
            precision_ratio_median=float(np.median(precision_ratio[valid])) if valid.any() else None)
        return chosen,valid,precision_ratio,stats
