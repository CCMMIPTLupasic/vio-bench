"""Estimate yaw from the component of feature motion perpendicular to the epipolar line."""
import numpy as np
from scipy.spatial.transform import Rotation as R
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)
def dot(a,b):return np.sum(a*b,axis=-1)
def rays(x,K):
    return np.column_stack(((x-K[:2,2])/K.diagonal()[:2],np.ones(len(x))))
def solve(matches,K,relative,offset,up):
    a=unit(rays(matches[:,:2],K));b=relative.apply(rays(matches[:,2:],K))
    p=offset-dot(a,offset)[:,None]*a
    f=K[0,0]
    # At zero residual, b + inverse_depth * offset is parallel to a.
    den=dot(p,p);rho=-dot(p,b)/np.maximum(den,1.e-12)
    n=unit(np.cross(a,offset))
    good=(den>.1**2)&(rho>=-2./(f*np.sqrt(np.maximum(den,1.e-12))))&(rho<.5)
    out={}
    for tag,use in [('all',good),('far',good&(rho<1./20.))]:
        x=b[use];N=n[use];yaw=0.
        out[tag]=np.nan;out[tag+'_n']=len(x);out[tag+'_sd']=np.nan
        if len(x)<12:continue
        for k in range(6):
            q=R.from_rotvec(yaw*up).apply(x)
            e=dot(N,q)*f;J=dot(N,np.cross(up,q))*f
            w=1/(1+(e/1.5)**2)
            H=np.sum(J**2*w)
            if H<1.e-6:break
            yaw-=np.sum(w*e*J)/H
        if (abs(e)<2.).sum()>=10 and (abs(e)<2.).mean()>=.5 and H>1.e-6:
            out[tag]=yaw;out[tag+'_sd']=np.rad2deg(1./np.sqrt(H))
    return out
