"""Use the most recently completed gyro increment to challenge a visual rotation."""
import numpy as np
from models import fit

def decide(pair,K,w,h,R,initial_pose,metric_points):
    n=len(pair.rho)
    seed,valid=initial_pose(pair,K)
    if n<12 or not valid:return None
    rotation=seed.copy()
    rotation[:3,:3]=R
    diff=np.linalg.norm(rotation[:3,:3]-seed[:3,:3])/np.sqrt(2.)*K[0,0]
    visual=fit(pair,K,w,h,seed,metric_points)
    gyro=fit(pair,K,w,h,rotation,metric_points)
    if visual is None or gyro is None:return None
    # Charge an additional log n for replacing the original rotation estimate.
    margin=gyro[3]-visual[3]
    change=bool(margin>np.log(n))
    return visual,gyro,[float(diff),float(margin),float(visual[2]),float(gyro[2]),int(change),float(gyro[5]-visual[5]),float(np.mean(abs(gyro[0]-gyro[4])))]

def combine(v,g,stats,fx,*,single=False,scale=.003):
    """Mix memberships, never the pose. Only the gyro candidate changes in the control."""
    # One prior on the rotation discrepancy, not one gyro observation per point.
    delta,margin=stats[:2]
    prior=3.5*np.log1p((delta/(scale*fx))**2/4.)
    alpha=float(1./(1.+np.exp(-np.clip(margin+prior,-35,35))))
    mv=v[0] if v[2] else np.ones_like(v[0])
    mg=(g[4] if single else g[0]) if g[2] else np.ones_like(g[0])
    value=(1-alpha)*mv+alpha*mg
    return value, bool(v[2] or g[2]), alpha, float(abs(value-mv).mean())
