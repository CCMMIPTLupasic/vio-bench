"""Use only the component supported by two selections of KLT correspondences."""
from .stereo_observer import Estimate,Tune
from dataclasses import dataclass
import numpy as np
@dataclass(frozen=True)
class Guard:
    band:float=.30
    response:str='sensitivity'
    period:float=10.
    noise:float=2.
    rank:float=1.
    paired:bool=False
    combine:str='minimum'
    boost:float=1.
class Double:
    def __init__(self,cfg=Guard()):
        self.c=cfg
        q=Tune(band=cfg.band,response=cfg.response,period=cfg.period,noise=cfg.noise,rank=cfg.rank,paired=cfg.paired)
        self.wide=Estimate(q);self.fast=Estimate(q)
    def step(self,t,wide,fast):
        c=self.c
        x=self.wide.update(t,wide)
        y=self.fast.update(t,fast)
        b1,u,h1=x[:3];b2,v,h2=y[:3]
        val=0.
        if u*v>0:
            val=np.sign(u)*min(abs(u),abs(v))
            if c.combine=='mid':val=.5*(u+v)
            if c.combine=='band':
                val*=1./(1.+((b1-b2)/max(.1,h1,h2))**2)
        return b1,float(np.clip(c.boost*val,-.10,.10)),b2,u,v,h1,h2
def dual(t,data,cfg):
    est=Double(cfg)
    return np.array([[x,*est.step(x,u,v)] for x,u,v in zip(t,data['all'],data['pixel6'])])
