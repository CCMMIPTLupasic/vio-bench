"""Model colored visual error separately from gyro correction.
The 3rd and 4th components explain graph disagreement, never drive gyro updates directly.
"""
import numpy as np
from adaptive_turn import AdaptiveTurn
MODES=('pair_static','visual_ar','bias_rw','visual_gain')
def solve(o,mode,tau=5.):
    drift=mode=='bias_rw'
    colored=mode!='pair_static'
    slope=mode=='visual_gain'
    noise=.003
    gain=.005
    P=np.diag([.02**2,gain**2,noise**2 if colored else 0.,gain**2 if slope else 0.])
    x=np.zeros(4)
    var=noise**2
    trace=[]
    for i,dt in enumerate(o['dt']):
        if i%2:
            s=slice(i-1,i+1)
            t=o['dt'][s]
            dur=t.sum()
            w=t@o['omega'][s]/dur
            z=t@o['graph'][s]/dur
            rho=np.exp(-dur/tau)
            F=np.array([1.,1.,rho,rho])
            x*=F
            P*=np.outer(F,F)
            if drift:P[0,0]+=dur*noise**2/60
            if colored:P[2,2]+=(1-rho*rho)*noise**2
            if slope:P[3,3]+=(1-rho*rho)*gain**2
            if np.isfinite(w+z):
                H=np.array([1.,w,1.,w])
                R=max(noise**2,var)
                U=P@H
                v=z-H@x
                Reff=R*np.sqrt(1.+v*v/(4*(H@U+R)))
                K=U/(H@U+Reff)
                x+=K*v
                A=np.eye(4)-np.outer(K,H)
                P=A@P@A.T+np.outer(K,K)*Reff
                a=np.exp(-dur/5.)
                var=a*var+(1-a)*min(9*R,v*v)
        trace.append([*x,P[0,0],P[1,1],P[2,2],P[3,3]])
    return np.array(trace)
def config(o,modes=MODES):
    result=[]
    for mode in modes:
        x=solve(o,mode)
        result.append((mode,AdaptiveTurn(x[:,1],x[:,0]-np.nan_to_num(o['old']),True)))
    return result
