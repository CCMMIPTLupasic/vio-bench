"""Causal innovation moments for a two-state yaw correction, with fixed EMA controls."""
import numpy as np
from state import RateState,estimate
from adaptive_turn import AdaptiveTurn
MODES=('equal','dual','long','output')
class Moments:
    def __init__(self,mean_time,energy_time):
        self.tau=np.array([mean_time,energy_time])
        self.mass=np.zeros(2)
        self.values=np.zeros((2,2))
    def push(self,dt,innovation,w):
        beta=np.exp(-dt/self.tau)
        self.values*=beta[:,None]
        self.mass*=beta
        if not np.isfinite(innovation+w):return np.zeros(2)
        g=np.array([innovation,w*innovation])
        self.values+=(1-beta[:,None])*np.array([g,g*g])
        self.mass+=1-beta
        m,v=self.values/self.mass[:,None]
        return np.clip(np.divide(m*m,v,out=np.zeros(2),where=v>0.),0.,1.)
def track(o,mode):
    f=RateState()
    tau={'equal':(1,1),'dual':(1,5),'long':(5,5),'output':(1,1),'control':(1,1),'null':(1,1),'null_long':(5,5),'null_output':(1,1)}[mode]
    moments=Moments(*tau)
    if mode.startswith("null"):
        from null_control import NullMoments
        moments=NullMoments(tau[0])
    rows=[]
    for dt,w,z in zip(o['dt'],o['omega'],o['graph']):
        f.P+=dt*f.Q
        H=np.array([1.,w]);e=z-H@f.x
        rel=moments.push(dt,e,w)
        if np.isfinite(w+z):
            R=max(f.noise**2,f.var)
            U=f.P@H
            S=H@U+R
            W=1./np.sqrt(1.+e*e/(4*S))
            K=U/(H@U+R/W)
            if mode not in ('output','null_output','control'):K*=rel
            f.x+=K*e
            A=np.eye(2)-np.outer(K,H)
            f.P=A@f.P@A.T+np.outer(K,K)*(R/W)
            a=np.exp(-dt/5.)
            f.var=a*f.var+(1-a)*min(9*R,e*e)
        rows.append([*f.x,*rel,f.P[0,0],f.P[1,1],f.P[0,1],e])
    return np.array(rows)
def config(o,modes=MODES):
    old=np.nan_to_num(o['old'])
    result=[]
    for mode in modes:
        x=track(o,mode)
        b,k=x[:,0]-old,x[:,1]
        if mode.endswith('output'):b=b*x[:,2];k=k*x[:,3]
        result.append((mode,AdaptiveTurn(k,b,True)))
    return result
