"""Empirical scale prior from causal KLT disparity votes, calibrated stereo only."""
from dataclasses import dataclass
from collections import deque
import numpy as np
@dataclass(frozen=True)
class Settings:
    reference:float=1.5
    noise:float=.30
    response:float=.125
    horizon:float=10.
    minimum:int=4
    mode:str='smooth'
    def __post_init__(self):
        if not (self.noise>0 and self.response>=0 and self.horizon>0 and self.minimum>=1):
            raise ValueError('invalid calibration')
class Filter:
    def __init__(self,cfg):
        self.cfg=cfg;self.buf=deque();self.last=-np.inf
    def update(self,t,votes):
        if not np.isfinite(t) or t<=self.last:raise ValueError('expected completed triplets in order')
        self.last=t;c=self.cfg
        while self.buf and self.buf[0][0]<t-c.horizon:self.buf.popleft()
        values=[x for x in votes if np.isfinite(x) and abs(x)<=6.]
        if values:self.buf.append((t,float(np.median(values))))
        if len(self.buf)<c.minimum:return c.reference,0.
        b=float(np.median([v for _,v in self.buf]))
        delta=c.reference-b
        if c.mode=='smooth':delta*=delta**2/(c.noise**2+delta**2)
        elif c.mode=='soft':delta=np.sign(delta)*max(0.,abs(delta)-c.noise)
        elif c.mode=='gate':
            if abs(delta)<c.noise:delta=0.
        elif c.mode!='raw':raise ValueError('unknown mode')
        return b,float(np.clip(delta*c.response,-.1,.1))

def prior_solver(original,nodes,pairs):
    # Add W[:,3]*target for each node only once to its RHS (no change to precision).
    shifted=[]
    for i,(A,r) in enumerate(pairs):
        q=r.copy()
        q[:4]+=nodes[i].target
        if i==len(nodes)-2:q[7:11]+=nodes[i+1].target
        shifted.append((A,q))
    return original(nodes,shifted)
