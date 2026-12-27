"""Causal linear filter. Coefficients describe a correction to raw yaw rate.
The estimated intercept is approximately minus the physical gyro bias.
"""
import numpy as np
class RateState:
    def __init__(self, *, diffusion=1., gain_prior=.005, noise=.003):
        self.x=np.zeros(2)
        self.P=np.diag([.02**2,gain_prior**2])
        self.Q=np.diag([.003**2/60,gain_prior**2/600])*diffusion**2
        self.noise=noise
        self.var=noise**2
    def step(self,dt,w,z):
        self.P+=dt*self.Q
        if not np.isfinite(w+z):return
        H=np.array([1.,w])
        r=z-float(H@self.x)
        U=self.P@H
        R=max(self.noise**2,self.var)
        S=float(H@U)+R
        # Robust innovation weighting, adapting the observation variance for later samples.
        W=1./np.sqrt(1.+r*r/(4*S))
        K=U/(H@U+R/W)
        self.x+=K*r
        A=np.eye(2)-np.outer(K,H)
        self.P=A@self.P@A.T+np.outer(K,K)*(R/W)
        a=np.exp(-dt/5.)
        self.var=a*self.var+(1-a)*min(9*R,r*r)

def estimate(obs,source='graph',block=0.,tau=0.,**opts):
    f=RateState(**opts)
    x=np.zeros(2)
    result=[]
    dtbuf=dur=omega=delta=0.
    for i,dt in enumerate(obs['dt']):
        w=obs['omega'][i]
        z=obs[source][i]
        dtbuf+=dt
        if np.isfinite(w+z):
            dur+=dt;omega+=dt*w;delta+=dt*z
        if dtbuf>=block:
            if dur>0:f.step(dtbuf,omega/dur,delta/dur)
            else:f.step(dtbuf,np.nan,np.nan)
            dtbuf=dur=omega=delta=0.
        beta=np.exp(-dt/tau) if tau else 0.
        x=beta*x+(1-beta)*f.x
        result.append([*x,*f.x,*np.sqrt(np.diag(f.P)),f.P[0,1],np.sqrt(f.var)])
    return np.array(result)
def read_obs(n,k=0):
    a=dict(np.load('result/'+n+'-measurement.npz'))
    return {key:v[k:] for key,v in a.items()}
