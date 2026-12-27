"""Estimate additive stereo offsets from derotated motion across a distribution of depths."""
import numpy as np
from scipy.spatial.transform import Rotation

def rays(p,K):
    return np.column_stack(((p-K[:2,2])/np.diag(K)[:2],np.ones(len(p))))

def parallax(A,B,q,K,R):
    """Signed inverse depth up to scale and transverse residual for each match."""
    x=rays(A,K)@R.T
    y=rays(B,K)
    n=np.cross(x,y)
    f=np.diag(K)[:2].mean()
    flow=f*(x[:,:2]-y[:,:2]*x[:,2:])
    p=np.linalg.norm(flow,axis=1)
    w=q/(1+p**2/400)
    for k in range(5):
        h=n.T@(n*w[:,None])
        eigen,basis=np.linalg.eigh(h)
        axis=basis[:,0]
        u=y[:,:2]*axis[2]-axis[:2]
        length=np.linalg.norm(u,axis=1)
        error=np.sum(n*axis,axis=1)*f/np.maximum(length,.06)
        w=q/np.maximum(length,.12)**2/(1.+(error/(3 if k<2 else 1.5))**2)
    inv=(flow*u).sum(1)/np.maximum(1.e-10,(u*u).sum(1))
    return inv*np.sign(np.median(inv)),error,p,length

def ray_fit(A,B,q,d,K,R,*,limit=2.,min_n=12):
    if len(A)<min_n:return None
    x,e,p,l=parallax(A,B,q,K,R)
    ok=(q>=.85)&(d>=limit)&(d<64)&(abs(e)<2)&(p>6)&(x>0)
    if ok.sum()<min_n:return None
    x,z,l=x[ok],d[ok],l[ok]
    if np.ptp(np.percentile(z,[20,80]))<2.:return None
    return x,z,l,A[ok]

def robust(x,z,l,style='mid'):
    # z = a*x - b. Zero point is profiled after fitting the unknown baseline.
    a=np.median(z/x); b=0.
    for i in range(8):
        s=np.sqrt(.30**2+(.65*a/np.maximum(l,.06))**2)
        r=a*x-z-b
        w=1./(np.maximum(s,.15)**2+(r/(3 if i<2 else 1.5))**2)
        W=w.sum();X=(w@x)/W;Z=(w@z)/W
        u=x-X;v=z-Z
        xx=(w*u)@u;zz=(w*v)@v;xz=(w*u)@v
        if xz<=1.e-9:return np.nan,0
        if style=='response':a=xz/xx
        elif style=='reverse':a=zz/xz
        elif style=='mid':a=np.sqrt(zz/xx)
        elif style=='deming':
            ratio=(.3/.65)**2*np.median(l)**2
            D=zz-ratio*xx
            a=(D+np.hypot(D,2*np.sqrt(ratio)*xz))/(2*xz)
        else:raise ValueError(style)
        b=a*X-Z
    info=W*xx/(xx+W*X*X)
    return b,info

def relative_rotation(t0,t1,stamps,omega,T):
    lo=np.searchsorted(stamps,t0,side='right')-1
    hi=np.searchsorted(stamps,t1,side='left')
    if lo<0 or t1<=t0 or hi<=lo or t1-stamps[hi-1]>.05:return None
    dt=np.diff(np.r_[t0,stamps[lo+1:hi],t1])
    if dt.max()>.05:return None
    matrices=Rotation.from_rotvec(omega[lo:hi]*dt[:,None]).as_matrix()
    U=T[:3,:3]
    R=U.T
    for M in matrices:R=R@M
    return (R@U).T
