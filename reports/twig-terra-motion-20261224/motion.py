"""Soft spatial support for multiple camera translations, conditioned on relative rotation."""
import numpy as np
from scipy.fft import rfftn,irfftn
from scipy.spatial import cKDTree
import cv2

def cloud(image,depth,K,stride=3):
    """Depth in metres^-1 at image pixel (u*stride,v*stride)."""
    v,u=np.nonzero(np.isfinite(depth)&(depth>0))
    z=1./depth[v,u]
    uv=np.c_[u,v]*stride
    ray=(uv-K[:2,2])/np.diag(K)[:2]
    xyz=np.c_[ray*z[:,None],z]
    cells=(uv[:,0]*6//image.shape[1])+6*(uv[:,1]*4//image.shape[0])
    c=cv2.GaussianBlur(image,(5,5),1.)[uv[:,1],uv[:,0]].astype(float)
    return xyz,c,cells

def peaks(a,b,cell=.04):
    # Zero borders keep wrapping out of the admissible translation range.
    shape=np.array([96,72,96])
    def grid(x):
        idx=np.rint(x/cell).astype(int)+[48,36,16]
        idx=idx[((idx>=10)&(idx<shape-10)).all(1)]
        flat=np.ravel_multi_index(idx.T,shape)
        occ=np.bincount(flat,minlength=np.prod(shape)).reshape(shape)
        return rfftn(np.minimum(occ,3).astype('f'))
    prod=grid(a)*np.conj(grid(b))
    corr=irfftn(prod/np.maximum(np.abs(prod),1.)**.55,s=shape)
    axis=np.arange(-17,18)
    C=corr[np.ix_(axis,axis,axis)].copy()
    out=[]
    for _ in range(4):
        idx=np.array(np.unravel_index(C.argmax(),C.shape))
        out.append(axis[idx]*cell)
        C[tuple(slice(max(0,i-2),i+3) for i in idx)]=-np.inf
    return np.array(out)

def candidates(prev,curr,R):
    A,ca,ga=prev
    B,cb,gb=curr
    if min(len(A),len(B))<32:
        return np.zeros((4,4))
    B=np.einsum('ij,kj->ki',R,B)
    seeds=peaks(A,B)
    def side(x,c,g):
        stride=max(1,len(x)//900)
        return cKDTree(x),x,c,g[::stride],x[::stride],c[::stride]
    left,right=side(A,ca,ga),side(B,cb,gb)
    def links(src,tgt,T,sign,sd):
        tree,x,color,*_=tgt
        cells,p,v=src[-3:]
        d,j=tree.query(p+sign*T,distance_upper_bound=sd*3.)
        j=np.minimum(j,len(x)-1)
        w=(1/(1+(d/sd)**2))**2/(1.+((v-color[j])/35.)**2)
        sums=np.bincount(cells,w,minlength=24)
        w=w/(3.+sums[cells])
        return w,sign*(x[j]-p)
    estimates=[]
    scores=[]
    for t in seeds:
        for sigma in [.045,.03,.021,.018]:
            u,uv=links(right,left,t,1,sigma)
            v,vu=links(left,right,t,-1,sigma)
            weight=u.sum()+v.sum()
            if weight<1.e-6:break
            t=((uv*u[:,None]).sum(0)+(vu*v[:,None]).sum(0))/weight
        estimates.append(t)
        scores.append(weight)
    return np.column_stack([estimates,scores])
