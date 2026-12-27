"""Sensor-only correction policies, evaluated after completion of each triplet."""
from dataclasses import dataclass
from collections import deque
import numpy as np
@dataclass(frozen=True)
class Policy:
    mode:str='rot'
    noise:float=.30
    response:float=.20
    length:float=10.
    support:int=4
    geometry:bool=False
    trust:bool=False
    def __post_init__(self):
        if self.mode not in ('fixed','rot','agree','consensus') or not (self.noise>=0 and self.length>0 and self.support>=1 and self.response>=0):
            raise ValueError('Bad correction parameters')

class Shift:
    def __init__(self,ref,cfg):
        self.ref=ref;self.cfg=cfg;self.q=deque();self.prev=-np.inf
    def update(self,t,fixed,rot):
        if t<=self.prev or not np.isfinite(t):raise ValueError('Non-monotonic time')
        if t-self.prev>=1:self.q.clear()
        self.prev=t;c=self.cfg
        while self.q and self.q[0][0]<t-c.length:self.q.popleft()
        v=fixed if c.mode=='fixed' else rot
        mask=np.isfinite(v[:,0])&(abs(v[:,0])<=6.)
        d=self.ref-v[:,0]
        if c.mode in ('agree','consensus'):
            mask&=(abs(fixed[:,0])<=6.)&(abs(fixed[:,0]-rot[:,0])<=.5)
            if c.mode=='agree':
                x=self.ref-fixed[:,0];d=np.where(d*x>0,np.sign(d)*np.minimum(abs(d),abs(x)),0.)
        if c.mode=='consensus' and (not mask[::2].any() or not mask[1::2].any()):mask[:]=False
        if mask.any():
            self.q.append((t,np.median(d[mask]),np.median(v[mask,2]),np.median(v[mask,1])))
        if len(self.q)<c.support:return np.nan,0.,0.,0.
        _,votes,disp,info=np.array(self.q).T
        delta=np.median(votes); mag=abs(delta)
        band=c.noise
        if c.trust:
            mad=1.4826*np.median(abs(votes-delta))
            se=max(mad,1/np.sqrt(max(1.,np.median(info))))/np.sqrt(len(self.q))
            band=np.hypot(band,2*se)
        response=c.response
        if c.geometry:response=1./max(2.,np.median(disp)-delta)
        s=np.sign(delta)*max(0.,mag-band)*response
        return float(self.ref-delta),float(np.clip(s,-.10,.10)),band,response

def trace(t,fixed,rot,ref,cfg):
    state=Shift(ref,cfg)
    return np.array([[x,*state.update(x,u,v)] for x,u,v in zip(t,fixed,rot)])
