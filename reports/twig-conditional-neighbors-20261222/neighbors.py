"""Cross-check a correspondence using local measurements in the reverse direction."""
import numpy as np
from scipy.spatial import cKDTree

def dense(z):
    # For a locally affine backward map, opposite samples average to the center.
    delta=z[:,2:10].reshape(-1,2,2,2).mean(axis=2)
    valid=z[:,11:15].reshape(-1,2,2).astype(bool).all(axis=2)
    norm=np.linalg.norm(delta,axis=-1)
    first=np.where(valid[:,0],norm[:,0],np.nan)
    residual=np.sum(delta*valid[:,:,None],axis=1)/np.maximum(1,valid.sum(1))[:,None]
    score=np.where(valid.any(1),np.linalg.norm(residual,axis=1),np.nan)
    both=valid.all(1)
    distance=np.linalg.norm(delta[:,0]-delta[:,1],axis=1)*.5
    consensus=np.where(both,np.maximum(0.,score-distance),np.nan)
    return np.column_stack((first,score,consensus,valid.sum(1)))

def existing(rows):
    # Backward tracks in the same packet already passed their own cycle test.
    score=np.full(len(rows),np.nan)
    for i,j in [(0,1),(1,0),(1,2),(2,1)]:
        use=(rows[:,0]==i)&(rows[:,1]==j)
        rev=rows[(rows[:,0]==j)&(rows[:,1]==i)]
        if len(rev)<2 or not use.any():continue
        y=rows[use,4:6]
        d,k=cKDTree(rev[:,2:4]).query(y,k=min(6,len(rev)),distance_upper_bound=20.)
        valid=(d>=4.)&(d<=20.)
        ok=valid.sum(1)>=2
        which=np.argsort(np.where(valid,d,np.inf),axis=1)[:,:2]
        ix=np.take_along_axis(k,which,axis=1)[ok]
        flow=(rev[ix,4:6]-rev[ix,2:4]).mean(1)
        center=rows[use,2:4][ok]-y[ok]
        score[np.flatnonzero(use)[ok]]=np.linalg.norm(flow-center,axis=1)
    return score

def multiplier(score,pixel=.7):
    return 1./(1.+np.square(np.nan_to_num(score,nan=0.)/pixel))
