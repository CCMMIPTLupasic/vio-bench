"""Existing adjacent KLT pairs, forward and reverse, in the first camera frame."""
import numpy as np
from ray_fit import unit,rays,dot

def observe_pair(group,slot,K,rel,disp,up):
    forward=group[(group[:,0]==slot)&(group[:,1]==slot+1)]
    reverse=group[(group[:,1]==slot)&(group[:,0]==slot+1)]
    prev=rays(np.vstack((forward[:,2:4],reverse[:,4:6])),K)
    now=rel.apply(rays(np.vstack((forward[:,4:6],reverse[:,2:4])),K))
    rho=np.r_[forward[:,6],reverse[:,6]].astype(float)
    # Epipolar residual does not need the absolute scale.
    a=unit(prev);b=unit(now)
    normal=np.cross(a,disp)
    mask=np.linalg.norm(normal,axis=1)>.01
    normals=unit(normal)
    err=dot(normals,b)*K[0,0]
    J=dot(normals,np.cross(up,b))*K[0,0]
    def estimate(m):
        j=J[m];e=err[m]
        if len(j)<12:return np.nan
        angle=0.
        for _ in range(5):
            r=e+j*angle
            w=1/(1+(r/1.5)**2)
            h=np.sum(w*j*j)
            if h<1.e-6:return np.nan
            angle-=np.sum(w*j*r)/h
        close=abs(e+j*angle)<2
        if close.sum()<10 or close.mean()<.5:return np.nan
        return angle
    return estimate(mask),estimate(mask&(rho>0)&(rho<.05))
