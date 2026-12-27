"""GT-free consistency of tracked bearings against a short raw gyro rotation and a robust translation axis."""
import numpy as np
from scipy.spatial.transform import Rotation


def rotations(clock,K,T,stamps,rates):
    """Body-to-world via left sample hold. Mark incomplete intervals invalid."""
    if len(clock)<2 or np.any(np.diff(clock)<=0):raise ValueError('Need strictly ordered camera data')
    knots=np.union1d(clock,stamps[(stamps>clock[0])&(stamps<clock[-1])])
    ids=stamps.searchsorted(knots[:-1],side='right')-1
    absent=(ids<0)|(knots[1:]-stamps[ids]>.05)
    delta=Rotation.from_rotvec(rates[ids]*np.diff(knots)[:,None]).as_matrix()
    r=T[:3,:3]
    R=np.eye(3)
    allR=[r]
    for v in delta:
        R=R@v
        allR.append(R@r)
    k=knots.searchsorted(clock)
    return np.array(allR)[k],np.r_[0,np.cumsum(absent)][k]

def ray_error(src,dst,q,K,R):
    """Estimate a unit translation up to sign by robustly intersecting epipolar planes."""
    f=np.diag(K)[:2];c=K[:2,2]
    def rays(x):return np.c_[(x-c)/f,np.ones(len(x))]
    a=np.einsum('ij,kj->ki',R,rays(src))
    b=rays(dst)
    # Plane normals are linear in the unknown translation. Reweight by
    # distance to the epipole to approximate pixel units.
    cross=np.cross(a,b)
    delta=np.linalg.norm(a[:,:2]/a[:,2:]-b[:,:2],axis=1)*f.mean()
    w=q/(1+delta**2/400)
    for i in range(5):
        h=np.einsum('ni,n,nj->ij',cross,w,cross)
        eigen,vec=np.linalg.eigh(h)
        axis=vec[:,0]
        line=np.cross(axis,a)
        length=np.linalg.norm(line[:,:2],axis=1)
        error=(line*b).sum(1)*f.mean()/np.maximum(length,.06)
        w=q/np.maximum(length,.12)**2/(1.+(error/(3 if i<2 else 1.5))**2)
    return error,line[:,:2]/np.maximum(length[:,None],1.e-6),axis,eigen

def context(error,n,xy,sigma=24.):
    # The vector projection is independent of the arbitrary translation sign.
    D=((xy[:,None,:]-xy[None,:,:])**2).sum(2)
    w=np.exp(-.5*D/sigma**2)
    np.fill_diagonal(w,0)
    w[D>(sigma*2.5)**2]=0
    sums=w.sum(1)
    w/=np.maximum(.5,sums[:,None])
    v=n*np.clip(error,-6,6)[:,None]
    local=np.einsum('ij,jk->ik',w,v)
    magnitude=np.linalg.norm(local,axis=1)
    alignment=(local*v).sum(1)/np.maximum(.5,np.linalg.norm(v,axis=1))
    return np.c_[magnitude,alignment,sums]

def check_pair(a,K,R,split=False):
    error,n,axis,eigs=ray_error(a[:,3:5],a[:,5:7],a[:,7],K,R)
    return np.c_[error,n,context(error,n,a[:,5:7]),np.full(len(a),eigs[0]/max(1.e-9,eigs[1]))]
