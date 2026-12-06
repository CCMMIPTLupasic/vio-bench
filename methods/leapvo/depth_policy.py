"""CPU stereo reliability gates; visual observations and depth initialization stay intact."""
import numpy as np


def stereo_matcher(cv2,ndisp,right=False):
    return cv2.StereoSGBM_create(minDisparity=-ndisp if right else 0,numDisparities=ndisp,blockSize=5,
        P1=8*25,P2=32*25,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def left_right_gate(left_disparity,right_disparity,ndisp,tolerance=1.):
    d=np.asarray(left_disparity);dr=np.asarray(right_disparity);h,w=d.shape
    y,x=np.indices(d.shape);xr=np.rint(x-d).astype(np.int32)
    inside=np.isfinite(d)&(xr>=0)&(xr<w)&(d>.5)
    sample=dr[y,np.clip(xr,0,w-1)]
    error=np.abs(d+sample)
    valid=inside&np.isfinite(sample)&(sample>-ndisp)&(sample<0)&(error<=tolerance)
    return valid,error


def point_prior_gate(candidates,pixel_gate,policy,seed):
    candidates=np.asarray(candidates,dtype=bool);gate=candidates&np.asarray(pixel_gate,dtype=bool)
    if policy=='random_lr1':
        indices=np.flatnonzero(candidates);keep=np.zeros_like(candidates)
        if gate.sum():keep[np.random.default_rng(seed).choice(indices,int(gate.sum()),replace=False)]=True
        return keep
    return gate
