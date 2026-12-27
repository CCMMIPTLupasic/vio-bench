"""Frozen causal scale-stage compatibility, not an internally estimated joint state.

The caller must supply provenance for the gains. Reusing an old visual-derived
gain series is a conditional reference comparison, not a self-contained online
joint scale estimator. This function neither estimates gains nor reads GT.
"""
import numpy as np


def apply_reference_gains(trajectory,applied_after,gains):
    tr=np.asarray(trajectory,float);ut=np.asarray(applied_after,float);ug=np.asarray(gains,float)
    if tr.ndim!=2 or tr.shape[1]!=8 or len(tr)<2 or not np.isfinite(tr).all() or np.any(np.diff(tr[:,0])<=0):
        raise ValueError('Finite increasing TUM trajectory required')
    if ut.ndim!=1 or ug.shape!=ut.shape or not np.isfinite(ut).all() or not np.isfinite(ug).all() or np.any(np.diff(ut)<=0) or np.any(ug<=0):
        raise ValueError('Finite increasing availability times and positive gains required')
    result=tr.copy()
    if not len(ut):return result
    interval=[]
    for a,b in zip(tr[:-1,0],tr[1:,0]):
        knots=np.r_[a,ut[(ut>a)&(ut<b)],b];mid=.5*(knots[:-1]+knots[1:]);ids=np.searchsorted(ut,mid,side='right')-1
        values=np.where(ids>=0,ug[np.maximum(ids,0)],1.)
        interval.append(float(np.dot(values,np.diff(knots))/(b-a)))
    result[1:,1:4]=tr[0,1:4]+np.cumsum(np.diff(tr[:,1:4],axis=0)*np.asarray(interval)[:,None],axis=0)
    return result
