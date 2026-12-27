"""Sensor-specific repeatability proxies without accessing ground truth."""
import numpy as np
from scipy.spatial.transform import Rotation
from replay import ROUTES,ProcessPoolExecutor
from pathlib import Path
import time
def visual(q,K):
    """Four disjoint fits. Forward rigid transforms in camera coordinates, no inertial prior."""
    f=K.diagonal()[:2];c=K[:2,2]
    inv=q[:,6]; X=np.column_stack(((q[:,2:4]-c)/f,np.ones(len(q))))
    obs=(q[:,4:6]-c)/f
    R=np.eye(3);t=np.zeros(3)
    # A rough initialization followed by Cauchy IRLS. Linearize left rotation on RX.
    M=np.zeros((len(q),2,3))
    M[:,0,0]=f[0];M[:,1,1]=f[1];M[:,:,2]=-obs*f
    J=np.empty((len(q),2,6))
    J[:,:,3:]=M*inv[:,None,None]
    for width in (20.,6.,2.,1.,1.,1.):
        Y=np.einsum('ij,kj->ik',X,R)
        Z=Y+inv[:,None]*t
        res=np.einsum('ijk,ik->ij',M,Z)
        J[:,:,:3]=np.cross(Y[:,None,:],M)
        w=(Z[:,2]>.1)/(1+np.sum(res*res,axis=1)/width**2)
        H=np.einsum('ijk,ijl,i->kl',J,J,w)+np.eye(6)*1.e-7
        delta=np.linalg.solve(H,-np.einsum('ijk,ij,i->k',J,res,w))
        R=Rotation.from_rotvec(delta[:3]).as_matrix().dot(R)
        t+=delta[3:]
    if (w>.1).sum()<6 or not np.isfinite(t).all():return None
    return R,-np.einsum('ij,i->j',R,t)
def by_group(q,K,rng):
    """Rotation and translation disagreement. The first and last two groups are disjoint."""
    n=len(q)
    if n<40:return np.full((2,2),np.nan)
    fits=[visual(q[g],K) for g in np.array_split(rng.permutation(n),4)]
    results=[]
    for a,b in (fits[:2],fits[2:]):
        if a is None or b is None:results.append([np.nan]*2)
        else:
            dr=(Rotation.from_matrix(a[0]).inv()*Rotation.from_matrix(b[0])).magnitude()
            results.append([dr,np.linalg.norm(a[1]-b[1])])
    return np.array(results)
def hf(t,y,start,end):
    l,r=t.searchsorted([start,end])
    ix=np.arange(l,r-2,3)
    w=((t[ix+1]-t[ix])/(t[ix+2]-t[ix]))[:,None]
    dev=(y[ix+1]-(1-w)*y[ix]-w*y[ix+2])/np.sqrt(1+w**2+(1-w)**2)
    return [np.median(np.linalg.norm(part,axis=1)) if len(part) else np.nan for part in (dev[::2],dev[1::2])]
