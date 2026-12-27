"""Small fixed window of organized RGB-D surface patches. No reference trajectory."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from dataclasses import dataclass

def stereo():
    return cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,
      uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

def stereo_z(engine,left,right,fb):
    disp=engine.compute(left,right).astype(np.float32)/16.
    valid=(disp>=2)&(disp+1.5<fb/.3)
    return np.divide(fb,disp+1.5,out=np.zeros_like(disp),where=valid)

@dataclass
class Surface:
    stride:int
    grid:np.ndarray
    def points(self):
        p=self.grid[:,:,:3].reshape(-1,3)
        return p[p[:,2]>0]

class Builder:
    def __init__(self,K,shape,stride=4):
        self.stride=stride
        v,u=np.mgrid[:shape[0]:stride,:shape[1]:stride]
        self.ray=np.stack(((u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones_like(v)),axis=2).astype(np.float32)
    def build(self,depth):
        # Depth must already be registered in rectified camera coordinates, metres.
        s=self.stride
        z=depth[::s,::s].astype(np.float32)
        z[~np.isfinite(z)|(z<=.3)]=0
        xyz=z[:,:,None]*self.ray
        grid=np.zeros((*z.shape,6),dtype=np.float32)
        r=2
        l=slice(r,-r)
        a,b,c,d=xyz[l,:-2*r],xyz[l,2*r:],xyz[:-2*r,l],xyz[2*r:,l]
        mid=xyz[l,l];z0=mid[:,:,2]
        ok=z0>0
        for p in (a,b,c,d):
            ok&=abs(z0-p[:,:,2])<(.08*z0+.04)
        normals=np.cross(b-a,d-c)
        n=np.sqrt(np.einsum('ijk,ijk->ij',normals,normals))
        ok&=n>1.e-9
        grid[l,l,:3]=np.where(ok[:,:,None],mid,0)
        grid[l,l,3:]=normals*(ok/np.maximum(n,1.e-9))[:,:,None]
        return Surface(s,grid)

def inverse(T):
    U=np.eye(4);U[:3,:3]=T[:3,:3].T;U[:3,3]=-U[:3,:3]@T[:3,3]
    return U

def delta(x):
    U=np.eye(4);U[:3,:3]=Rotation.from_rotvec(x[:3]).as_matrix();U[:3,3]=x[3:]
    return U

def correspond(x,target,T,K):
    # x in anchor coordinates. T maps anchor to target.
    p=np.einsum("ij,kj->ik",x,T[:3,:3])+T[:3,3]
    zz=p[:,2]
    inv=1/np.maximum(zz,.1)
    u=np.rint((K[0,0]*p[:,0]*inv+K[0,2])/target.stride).astype(np.int32)
    v=np.rint((K[1,1]*p[:,1]*inv+K[1,2])/target.stride).astype(np.int32)
    h,w=target.grid.shape[:2]
    i=np.flatnonzero((zz>.3)&(u>=0)&(u<w)&(v>=0)&(v<h))
    q=target.grid[v[i],u[i]]
    z=q[:,2]
    good=(z>0)&(abs(z-zz[i])<.08*z+.05)
    j=i[good];q=q[good]
    n=q[:,3:]
    err=np.einsum('ij,ij->i',p[j]-q[:,:3],n)
    N=np.einsum("ij,jk->ik",n,T[:3,:3])
    J=np.column_stack((np.cross(x[j],N),N))
    # Approximate range noise plus a floor for registration / surface error.
    sd=.025+.005*q[:,2]**2*np.abs(np.einsum('ij,ij->i',q[:,:3],n)/q[:,2])
    w=1/(sd**2+(err/2.5)**2)
    return J,err,w

def register(source,targets,guess,K,iters=7,cap=1800):
    """Estimate transform from current to anchor. Targets contain (surface, target_from_anchor)."""
    X=source.points()
    if len(X)>cap:X=X[np.linspace(0,len(X)-1,cap,dtype=int)]
    T=guess.copy()
    if len(X)<60:return None
    for _ in range(iters):
        p=np.einsum("ij,kj->ik",X,T[:3,:3])+T[:3,3]
        H=np.zeros((6,6));b=np.zeros(6);count=0;ss=0.
        for grid,U in targets:
            J,e,w=correspond(p,grid,U,K)
            if not len(e):continue
            H+=np.einsum('ij,ik,i->jk',J,J,w)
            b+=np.einsum('ij,i,i->j',J,e,w);count+=len(e)
            ss+=np.sum(w*e*e)
        if count<60:return None
        try:step=np.linalg.solve(H,-b)
        except np.linalg.LinAlgError:return None
        if not np.isfinite(step).all() or np.linalg.norm(step[:3])>.1 or np.linalg.norm(step[3:])>1.:return None
        T=delta(step)@T
        if np.linalg.norm(step[:3])<1.e-5 and np.linalg.norm(step[3:])<1.e-4:break
    try:P=np.linalg.inv(H)
    except np.linalg.LinAlgError:return None
    if not np.isfinite(P).all():return None
    return T,P,count,count/(len(X)*len(targets)),np.sqrt(ss/count)
