"""Nested models for relative clock offset. A constant, a grid random walk, and evidence averaging."""
import numpy as np
from clock_model import prefix,at,R
GRID=np.arange(-16.,16.1,1.)
SD=np.deg2rad(2.**np.arange(-9.,1.1,.5))
WALKS=np.array([0.,.125,.5,2.])
def residuals(t,s,w,optical):
    angles=prefix(s,w)
    p=R.from_rotvec(np.nan_to_num(optical))
    ok=np.isfinite(optical).all(1)&(t[:-1]>=s[0]+.016)&(t[1:]<=s[-1]-.016)
    err=[]
    for lag in GRID:
        q=at(t+lag*.001,s,w,angles)
        err.append((q[:-1].inv()*q[1:]*p.inv()).magnitude())
    return np.array(err).T,ok
def posterior(t,s,w,optical):
    err,ok=residuals(t,s,w,optical)
    prob=np.ones((len(WALKS),len(GRID),len(SD)))
    prob/=prob.sum(axis=(1,2),keepdims=True)
    evidence=np.zeros(len(WALKS))
    trace=[]
    for i,dt in enumerate(np.diff(t)):
        # Equal priors on discrete walk models. "moderate" denotes 0.5 ms/sqrt(s).
        pm=np.exp(evidence-evidence.max());pm/=pm.sum()
        est=np.einsum('ijk,j->i',prob,GRID)
        trace.append([est[0],est[2],est@pm,*pm])
        if ok[i]:
            log=-3*np.log(SD)-3*np.log1p((err[i,:,None]/SD)**2/3.)
            prob*=np.exp(log-log.max())[None,:,:]
            mass=prob.sum((1,2))
            prob/=mass[:,None,None]
            evidence+=np.log(mass)+log.max()
        # Reflect the two end states. Interior variance is q^2 dt.
        q=.5*dt*WALKS**2
        if q.max()>.5:raise ValueError('Grid transition needs substeps')
        flow=(prob[:,1:,:]-prob[:,:-1,:])*q[:,None,None]
        prob[:,:-1]+=flow;prob[:,1:]-=flow
    trace=np.array(trace)
    assert np.isfinite(trace).all() and np.allclose(trace[:,3:].sum(1),1)
    return trace,evidence
