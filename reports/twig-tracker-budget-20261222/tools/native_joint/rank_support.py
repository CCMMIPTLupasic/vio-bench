"""Combine parallel flow and projected stereo before selecting the largest shifts."""
import numpy as np


def fused_flow(flow, forecast, a, pixel=.7, stereo=.5):
    vp=(a*stereo)**2
    return (vp*flow+pixel**2*forecast)/(vp+pixel**2)


def rank_support(ratio,px,epi,noise,rows,fb,count):
    ok=(ratio>.3)&(ratio<3)&(epi<noise.cross_track_px)
    idx=np.flatnonzero(ok)
    parallel=np.sqrt(np.maximum(0.,px[idx]**2-epi[idx]**2))
    forecast=parallel/ratio[idx]
    a=forecast/(fb*rows[idx,6])
    score=fused_flow(parallel,forecast,a,noise.pixel)
    out=np.zeros(len(rows),bool)
    if count:
        out[idx[np.argsort(score,kind='stable')[-count:]]]=True
    assert out.sum()==count
    return out
