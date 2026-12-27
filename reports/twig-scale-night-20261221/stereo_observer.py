"""Estimate additive error of the *applied* disparity, in pixels.

The six nuisance parameters are relative translation scaled by fB, plus
a residual gyro rotation measured in pixels at the focal length. All slide
together with the added disparity. Input is already calibrated.
"""
import numpy as np
from collections import deque
from dataclasses import dataclass

def fit(A,B,d,K,R,*,parallax=0.,rot_sd=1.,sd=.3,flow=.6,niter=6):
    if len(A)<20 or R is None:return
    f=np.diag(K)[:2]
    x=((A-K[:2,2])/f)@R[:,:2].T+R[:,2]
    y=(B-K[:2,2])/f
    z=f*(x[:,:2]-x[:,2:]*y)
    good=(np.sum(z*z,axis=1)>parallax**2)&(d>0)&np.isfinite(d)
    if good.sum()<20:return
    x=x[good];y=y[good];z=z[good];d=np.asarray(d[good],float)
    M=np.zeros((len(d),2,3))
    M[:,0,0]=f[0];M[:,1,1]=f[1];M[:,:,2]=-y*f
    W=np.zeros((len(d),3,3))
    W[:,0,1]=x[:,2];W[:,0,2]=-x[:,1];W[:,1,2]=x[:,0]
    W-=W.transpose(0,2,1).copy()
    L=(M@W)/f.mean()
    w0=1./(4.+d*d)
    p=np.zeros(7)
    D=M*d[:,None,None]
    H=np.einsum('ijk,ijl,i->kl',D,D,w0)
    try:p[:3]=np.linalg.solve(H,-np.einsum('ijk,ij,i->k',D,z,w0))
    except np.linalg.LinAlgError:return
    prior=np.diag([0.,0.,0.,rot_sd**-2,rot_sd**-2,rot_sd**-2,0.])
    J=np.empty((len(x),2,7))
    J[:,:,3:6]=L
    for j in range(niter):
        u=M@p[:3]
        J[:,:,:3]=M*(d+p[6])[:,None,None]
        J[:,:,6]=u
        err=z+u*(d+p[6])[:,None]+L@p[3:6]
        uu=sd**2/(flow**2+sd**2*(u*u).sum(1))
        wr=(err-u*(uu*(u*err).sum(1))[:,None])/(flow**2)
        wJ=(J-np.einsum('ij,ik,i->ijk',u,np.einsum('ij,ijk->ik',u,J),uu))/(flow**2)
        dist=(err*wr).sum(1)
        w=1/(1+dist/(16 if j<2 else 4))
        H=np.einsum('ijk,ijl,i->kl',J,wJ,w)+prior
        g=-np.einsum('ijk,ij,i->k',J,wr,w)-prior@p
        try:
            v=np.linalg.solve(H[:-1,:-1],H[:-1,-1])
            info=H[-1,-1]-v@H[:-1,-1]
            if info<.1:return
            step=np.linalg.solve(H[:-1,:-1],g[:-1])
        except np.linalg.LinAlgError:return
        db=np.clip((g[-1]-v@g[:-1])/info,-1.5,1.5)
        p[:-1]+=step-v*db;p[-1]+=db
        if abs(p[-1])>6:return
    if not np.isfinite(p).all() or info<1 or (dist<9).sum()<20:return
    # t(b=0) ~= t_hat + v_t * b_hat. The first-order conversion
    # from offset to metric scale depends on the distribution of depths.
    sensitivity=p[:3]@v[:3]/max(p[:3]@p[:3],1.e-12)
    med=np.median(d)
    return np.array([p[-1],info,sensitivity,med,np.linalg.norm(p[3:6]),np.median(np.sqrt(dist)),len(d)])

@dataclass(frozen=True)
class Tune:
    band:float=.30
    response:str='sensitivity'
    period:float=10.
    minimum:int=4
    noise:float=2.
    rank:float=1.
    paired:bool=False
    def __post_init__(self):
        if not (self.period>0 and self.minimum>=1 and self.band>=0 and self.noise>=0 and self.rank>=1 and self.response in ('raw','median','sensitivity','constant')):
            raise ValueError('invalid stereo tuning')

class Estimate:
    def __init__(self,cfg=Tune()):
        self.buf=deque();self.prev=-np.inf;self.c=cfg
    def update(self,t,meas):
        c=self.c
        if t<=self.prev or not np.isfinite(t):raise ValueError('non-monotonic clock')
        if t-self.prev>=1:self.buf.clear()
        self.prev=t
        while self.buf and self.buf[0][0]<t-c.period:self.buf.popleft()
        k=np.isfinite(meas).all(1)&(meas[:,1]>=c.rank)&(meas[:,2]>0.)
        if k.any() and (not c.paired or (k[::2].any() and k[1::2].any())):
            self.buf.append((t,*np.median(meas[k,:4],axis=0)))
        if len(self.buf)<c.minimum:return np.nan,0.,0.,0.,len(self.buf)
        _,b,info,h,d=np.array(self.buf).T
        delta=np.median(b)
        mad=1.4826*np.median(np.abs(b-delta))
        se=max(mad,1/np.sqrt(np.median(info)))/np.sqrt(len(b))
        band=np.hypot(c.band,c.noise*se)
        response={'raw':.20,'median':1./np.median(d),'sensitivity':np.median(h),'constant':.125}[c.response]
        mag=max(0.,abs(delta)-band)*np.clip(response,0,.4)
        scale=-np.sign(delta)*min(.1,mag)
        return delta,scale,band,response,len(b)
def history(t,data,cfg):
    est=Estimate(cfg)
    return np.array([[x,*est.update(x,r)] for x,r in zip(t,data)])
