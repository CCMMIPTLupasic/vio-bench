"""Profile a per-target pixel shift with a group-L1 penalty.

This is exactly radial Huber in whitened pixel space, not an independent error
measurement. It leaves registered depth factors and original tracker UV intact.
No inference/GPU/GT, query reseeding or calibrated uncertainty is provided.
"""
import numpy as np


def profile_pixel_shift(predicted_minus_observed,whitener,threshold,*,is_query=None):
    e=np.asarray(predicted_minus_observed,float);W=np.asarray(whitener,float)
    if e.ndim!=2 or e.shape[1]!=2 or W.shape!=(len(e),2,2) or not np.isfinite(np.r_[e.ravel(),W.ravel(),threshold]).all() or threshold<=0:
        raise ValueError('Finite pixel errors, whiteners and positive threshold required')
    if np.any(np.linalg.det(W)==0):raise ValueError('Nonsingular pixel whitener required')
    query=np.zeros(len(e),bool) if is_query is None else np.asarray(is_query)
    if query.dtype.kind!='b' or query.shape!=(len(e),):raise ValueError('Boolean query mask required')
    white=np.einsum('nij,nj->ni',W,e);length=np.linalg.norm(white,axis=1)
    fraction=np.maximum(0.,1-threshold/np.maximum(length,1e-300));fraction[query]=0.
    delta=e*fraction[:,None];dw=white*fraction[:,None];remaining=white-dw
    pixel_cost=.5*np.einsum('ni,ni->n',remaining,remaining)
    correction_cost=threshold*np.linalg.norm(dw,axis=1)
    return dict(delta_px=delta,whitened_delta=dw,profiled_cost=pixel_cost+correction_cost,
        pixel_cost=pixel_cost,correction_cost=correction_cost,
        scope='conditional MAP pixel shift, not measured tracking truth; no depth resampling or future CT3 mutation')
