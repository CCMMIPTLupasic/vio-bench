"""Local geometric uncertainty. Association ambiguity is not depth sensor noise."""
import numpy as np
from scipy import linalg


def pixel_covariance(provided,confidence,sigma,power,mode,is_query):
    if mode not in ('required','nominal') or not np.isfinite([sigma,power]).all() or sigma<=0 or power<0:raise ValueError('Invalid covariance policy')
    C=np.eye(2)*sigma**2 if provided is None else np.asarray(provided,float)
    if C.shape!=(2,2) or not np.isfinite(C).all() or not np.allclose(C,C.T) or np.linalg.eigvalsh(C).min()<=0:raise ValueError('SPD covariance required')
    if is_query:return C.copy()
    if not np.isfinite(confidence):
        if mode=='nominal' and np.isnan(confidence):return C.copy()
        raise ValueError('Raw target confidence required')
    if not 0<=confidence<=1:raise ValueError('Invalid confidence')
    if confidence==0:return None
    if provided is not None:return C.copy() # Already a measurement covariance.
    return C/(float(confidence)**power)


def whiten_observation(ru,rd,precision,C,gradient,ambiguous):
    ru=np.asarray(ru,float);g=np.asarray(gradient,float)
    pixel=linalg.solve_triangular(linalg.cholesky(C,lower=True),ru,lower=True)
    if precision==0 or ambiguous:return pixel
    if precision<0 or not np.isfinite([rd,precision]).all():raise ValueError('Invalid depth factor')
    return np.r_[pixel,(rd-g@ru)*np.sqrt(precision)]


def initialize_points(Twc,K,frames,ids,uv,rho,precision,nominal_depth):
    inverse=np.linalg.inv(K);out={}
    for pid in np.unique(ids):
        rows=np.flatnonzero(ids==pid);rays=np.c_[uv[rows],np.ones(len(rows))]@inverse.T
        depth_rows=rows[precision[rows]>0]
        if len(depth_rows):
            i=int(depth_rows[0]);ray=inverse@np.r_[uv[i],1.];T=Twc[frames[i]]
            P=T[:3,:3]@(ray/rho[i])+T[:3,3]
        else:
            A=np.zeros((3,3));b=np.zeros(3)
            for idx,ray in zip(rows,rays):
                T=Twc[frames[idx]];direction=T[:3,:3]@ray;direction/=np.linalg.norm(direction)
                projection=np.eye(3)-np.outer(direction,direction);A+=projection;b+=projection@T[:3,3]
            if len(rows)>1 and np.linalg.cond(A)<1e8:
                P=linalg.solve(A,b,assume_a='sym')
            else:
                T=Twc[frames[rows[0]]];P=T[:3,:3]@(rays[0]*nominal_depth)+T[:3,3]
        if not np.isfinite(P).all():raise ValueError('Nonfinite landmark initialization')
        out[int(pid)]=P
    return out


def marginal_covariance(jacobian,indices,rcond=1e-10):
    J=jacobian.toarray() if hasattr(jacobian,'toarray') else np.asarray(jacobian,float)
    if J.ndim!=2 or not np.isfinite(J).all():return None,'nonfinite_information'
    # Rank is checked after column equilibration: metres/radians/bias units must
    # not turn a well-determined large variance into a false numerical nullspace.
    scale=np.sqrt(np.sum(J*J,axis=0))
    if np.any(scale<=0) or not np.isfinite(scale).all():return None,'singular_undamped_information'
    normalized=J/scale
    H=linalg.blas.dgemm(1.,normalized,normalized,trans_a=True)
    vals,vecs=linalg.eigh(H)
    if len(vals)==0 or vals[-1]<=0 or vals[0]<=rcond*vals[-1]:return None,'singular_undamped_information'
    idx=np.asarray(indices,int);v=vecs[idx,:]
    C=linalg.blas.dgemm(1.,v/vals,v,trans_b=True)/np.outer(scale[idx],scale[idx])
    if not np.isfinite(C).all():return None,'nonfinite_information'
    return .5*(C+C.T),'local_undamped_curvature_not_calibrated_posterior'
