"""Evaluation only: sensor-point positions, common-support scale1 APE.

No weight generation, fitting of model parameters or fabricated GT orientations.
The frozen primary policy is nearest association max_diff=.08s; bounded linear
GT interpolation is a separately labelled timing-sensitivity diagnostic.
"""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def sensor_positions(trajectory,lever):
    a=np.asarray(trajectory,float);lever=np.asarray(lever,float)
    if a.ndim!=2 or a.shape[1]!=8 or len(a)<3 or not np.isfinite(a).all() or np.any(np.diff(a[:,0])<=0) or lever.shape!=(3,) or not np.isfinite(lever).all():raise ValueError('Finite increasing TUM poses and calibrated lever required')
    R=Rotation.from_quat(a[:,4:8]).as_matrix()
    position=a[:,1:4]+np.einsum('nij,j->ni',R,lever)
    return np.column_stack([a[:,0],position])


def rigid_errors(estimated,truth):
    p=np.asarray(estimated,float);g=np.asarray(truth,float)
    if p.shape!=g.shape or p.ndim!=2 or p.shape[1]!=3 or len(p)<3 or not np.isfinite(np.r_[p.ravel(),g.ravel()]).all():raise ValueError('Matched finite3D positions required')
    pc=p.mean(0);gc=g.mean(0);u,_,vt=np.linalg.svd(np.einsum('ni,nj->ij',p-pc,g-gc))
    if np.linalg.det(vt.T@u.T)<0:vt[-1]*=-1
    R=vt.T@u.T;t=gc-R@pc;error=np.linalg.norm(np.einsum('ij,nj->ni',R,p)+t-g,axis=1)
    return dict(ape_rmse_m=float(np.sqrt(np.mean(error**2))),ape_median_m=float(np.median(error)),rotation=R.tolist(),translation_m=t.tolist(),errors_m=error.tolist())


def interpolated_sensitivity(gt,estimates,*,max_gap_s=.3):
    """Fixed camera-time intersection, no extrapolation, positions only."""
    gt=np.asarray(gt,float)
    if gt.ndim!=2 or gt.shape[1]<4 or not np.isfinite(gt[:,:4]).all() or np.any(np.diff(gt[:,0])<=0):raise ValueError('Finite increasing position GT required')
    times=next(iter(estimates.values()))[:,0]
    if any(not np.array_equal(a[:,0],times) for a in estimates.values()):raise ValueError('Timing sensitivity needs equal native timestamp support')
    hi=np.searchsorted(gt[:,0],times,side='left');exact=(hi<len(gt))&(gt[np.minimum(hi,len(gt)-1),0]==times)
    valid=(hi>0)&(hi<len(gt));gap=np.full(len(times),np.inf);idx=np.flatnonzero(valid);gap[idx]=gt[hi[idx],0]-gt[hi[idx]-1,0]
    valid=exact|(valid&(gap<=max_gap_s));t=times[valid]
    if len(t)<3:raise ValueError('Insufficient bounded GT interpolation support')
    truth=np.column_stack([np.interp(t,gt[:,0],gt[:,j]) for j in [1,2,3]])
    variants={key:rigid_errors(a[valid,1:4],truth) for key,a in estimates.items()}
    return dict(available=True,scope='secondary bounded linear GT-position interpolation, not nearest primary metric',max_gap_s=max_gap_s,common_samples=len(t),timestamps_s=t.tolist(),GT_positions_m=truth.tolist(),variants=variants)


def evaluate_case(gt,trajectories,lever,*,max_diff_s=.08):
    from tools.gpu_handoff.shared_ape import compare
    estimates={k:sensor_positions(v,lever) for k,v in trajectories.items()}
    primary=compare(gt,estimates,max_diff_s,0.)
    try:secondary=interpolated_sensitivity(gt,estimates)
    except ValueError as error:secondary=dict(available=False,reason=str(error),scope='optional timing sensitivity unavailable; primary retained')
    return dict(primary=primary,timing_sensitivity=secondary,lever_in_output_frame_m=np.asarray(lever).tolist(),GT_orientation_used=False)

