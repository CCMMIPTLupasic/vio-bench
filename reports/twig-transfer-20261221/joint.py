"""Pairwise online estimator of two gyro corrections and a KLT-specific rate error.
Units are radians, seconds. No GT input. Graph and KLT share the raw gyro integral.
"""
import numpy as np
from joint_turn import JointTurn
from prior import value
MODES={'no_visual':0.,'short':1.,'long_visual':5.,'constant':np.inf}
def estimate_bias(o,sd,tau,*,nu=5.,noise=.003,scale_prior=.005,shared=.5):
    x=np.zeros(3)
    initial=np.array([.02**2,scale_prior**2,noise**2 if tau else 0.])
    P=np.diag(initial)
    rows=[]
    for j in range(0,len(sd),2):
        s=slice(j,j+2)
        dt=o['dt'][s];dur=dt.sum()
        rho=np.exp(-dur/tau) if tau else 0.
        f=np.array([1.,1.,rho])
        x*=f;P*=np.outer(f,f)
        P[0,0]+=dur*(noise**2/60.)
        P[2,2]+=(1.-rho**2)*initial[2]
        predicted=x.copy()
        w=dt@o['omega'][s]/dur
        z=dt@o['graph'][s]/dur
        k=dt@o['klt'][s]/dur
        sigma=np.sqrt(dt@np.square(sd[s])/dur)
        robust=0.
        if len(dt)==2 and np.isfinite(w+z):
            # Paired angular velocities, with a shared gyro noise component.
            H=np.array([[1.,w,0.],[1.,w,1.]])
            y=np.array([z,k])
            if not np.isfinite(k+sigma):
                H=H[:1];y=y[:1]
            R=np.full((len(y),len(y)),shared*noise**2)
            R[0,0]=noise**2
            if len(y)==2:R[1,1]+=(.75*sigma)**2
            U=P@H.T;S=H@U+R
            e=y-H@x
            d=e@np.linalg.solve(S,e)
            robust=(nu+len(y))/(nu+d) if np.isfinite(nu) else 1.
            V=R/robust
            K=np.linalg.solve(H@U+V,U.T).T
            x+=K@e
            A=np.eye(3)-K@H
            P=A@P@A.T+K@V@K.T
        # Apply only the visual bias predicted BEFORE seeing this pair.
        # Apply the gyro posterior only after the pair has completed.
        for h in range(len(dt)):
            rows.append([*(x[:2] if h==1 else predicted[:2]),predicted[2],
                         *(x if h==1 else predicted),robust if h==1 else 0.])
    return np.array(rows)
def config(n,obs,k=0):
    sd=np.load('result/'+n+'-sigma.npy')[k:]
    old=np.nan_to_num(obs['old'])
    c=[]
    for mode,tau in MODES.items():
        x=estimate_bias(obs,sd,tau)
        c.append((mode,JointTurn(x[:,1],x[:,0]-old,x[:,2])))
        if mode=='short':
            c.append(('fixed_visual',JointTurn(np.full(len(sd),value()),np.zeros_like(old),x[:,2],False)))
    return c
