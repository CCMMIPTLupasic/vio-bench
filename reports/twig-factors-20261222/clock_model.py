"""Estimate camera-IMU delay from past optical rotations. No reference or route identity."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.special import logsumexp

def prefix(s,w,linear=False):
    """Piecewise constant preintegration. Linear integrates the interpolated midpoint sample."""
    rate=.5*(w[:-1]+w[1:]) if linear else w[:-1]
    inc=R.from_rotvec(rate*np.diff(s)[:,None]).as_matrix()
    k=1
    while k<len(inc):
        inc[k:]=np.einsum('ijk,ikl->ijl',inc[:-k],inc[k:])
        k*=2
    return R.from_matrix(np.concatenate([np.eye(3)[None],inc]))

def at(t,s,w,angles,linear=False):
    i=(s.searchsorted(t,side='right')-1).clip(0,len(s)-2)
    span=(t-s[i])[:,None]
    rate=w[i]
    if linear:rate=rate+.5*span*(w[i+1]-rate)/(s[i+1]-s[i])[:,None]
    return angles[i]*R.from_rotvec(rate*span)

def delay(t,s,w,optical,linear=False):
    """One bounded grid, one observation per interval, applied only from the next interval.
    Conditional likelihood Student t(3) with a per-axis angular scale marginalized
    over a log grid. The optical estimate is conditional on the same pair of frames.
    The scores are not calibrated credible intervals.
    """
    grid=np.arange(-16.,16.1,1.)*.001
    sigma=np.deg2rad(2.**np.arange(-9.,1.1,.5))
    g=prefix(s,w,linear)
    p=R.from_rotvec(np.nan_to_num(optical))
    ok=np.isfinite(optical).all(1)&(t[:-1]>=s[0]-grid.min())&(t[1:]<=s[-1]-grid.max())
    err=[]
    for lag in grid:
        q=at(t+lag,s,w,g,linear);err.append((q[:-1].inv()*q[1:]*p.inv()).magnitude())
    err=np.asarray(err).T
    logw=np.zeros((len(grid),len(sigma)))
    output=[]
    for i,available in enumerate(ok):
        posterior=logsumexp(logw,axis=1)
        prob=np.exp(posterior-logsumexp(posterior))
        center=prob@grid
        output.append([center,np.sqrt(prob@(grid-center)**2),available])
        if available:
            logw-=3*np.log(sigma)+3*np.log1p((err[i,:,None]/sigma)**2/3.)
            logw-=logw.max()
    return np.array(output)

def retime(t,s,w,f,tau):
    """Map original samples to camera intervals. Hold first sample at an uncovered left boundary.
    No clock-rate term is introduced on changes of the estimated offset.
    Duplicate old boundary samples are removed. A new held sample starts each interval.
    """
    if np.all(tau==0.):return s,w,f
    a=t
    pieces=[];indices=[]
    lo=int(s.searchsorted(t[0]));hi=int(s.searchsorted(t[-1]+tau[-1]-1.e-10))
    pieces.append(s[:lo]);indices.append(np.arange(lo))
    for j,d in enumerate(tau):
        start=a[j];end=a[j+1]
        cut=s.searchsorted([start+d,end+d],side='right')
        if cut[1]==0:continue
        L=max(0,cut[0]-1)
        loc=s[L:cut[1]]-d
        if not len(loc):continue
        loc[0]=max(start,loc[0]) if L==0 else start
        ok=(loc>=start)&(loc<end-1.e-10)
        pieces.append(loc[ok]);indices.append(np.arange(L,cut[1])[ok])
    pieces.append(s[hi:]-tau[-1]);indices.append(np.arange(hi,len(s)))
    st=np.concatenate(pieces);idx=np.concatenate(indices)
    keep=np.r_[True,np.diff(idx)!=0]
    st=st[keep];idx=idx[keep]
    assert np.min(np.diff(st))>0.
    return st,w[idx],f[idx]
