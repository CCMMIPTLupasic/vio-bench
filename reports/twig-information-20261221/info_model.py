"""Experimental causal scalar yaw models. All rates in rad/s.
No GT, route name or index-based tuning is used in the estimator.
"""
import numpy as np
from adaptive_turn import AdaptiveTurn
MODES=('pair','phase','schur','schur_k','disagree')
def solve(o,mode,window=5.):
    # Fixed hyperparameters inherited from the earlier scalar yaw model.
    noise=.003
    gain=.005
    phase=mode=='phase'
    schur=mode in ('schur','schur_k','disagree')
    stride=1 if phase else 2
    P=np.diag([.02**2,gain**2,noise**2])
    Q=np.diag([noise**2/60,gain**2/600,0.])
    x=np.zeros(3);var=noise**2
    result=[]
    S=np.zeros((3,3));I=0.;rhs=0.;elapsed=0.
    info=0.;cov=gain**2
    for i,dt in enumerate(o['dt']):
        if (i+1)%stride==0:
            s=slice(i+1-stride,i+1)
            times=o['dt'][s]
            dur=sum(times)
            w=times@o['omega'][s]/dur
            z=times@o['graph'][s]/dur
            elapsed+=dur
            P+=dur*Q
            if np.isfinite(w+z):
                # Alternating error in angular increments for the two halves.
                H=np.array([1.,w,(-1.)**i if phase else 0.])
                R=max(noise**2,var)
                if mode=='disagree':
                    y=times@o['klt'][s]/dur
                    if np.isfinite(y):R+=.5*(y-z)**2
                U=P@H
                v=z-H@x
                Reff=R*np.sqrt(1.+v*v/(4*(H@U+R)))
                if schur:
                    # Each block has a free intercept. Only within-block
                    # variation of angular velocity informs the common slope.
                    h=np.array([1.,w,z])
                    S+=np.outer(h,h)/Reff
                    local=max(0.,S[1,1]-S[0,1]**2/S[0,0])
                    cross=S[1,2]-S[0,1]*S[0,2]/S[0,0]
                    info=I+local
                    cov=1./(1./gain**2+info)
                    x[1]=cov*(rhs+cross)
                    # Conditional bias estimate. The slope is held fixed here.
                    u=P[0,0]
                    ka=u/(u+Reff+w*w*cov)
                    x[0]+=ka*(z-x[1]*w-x[0])
                    P[0,0]=u*(1-ka)
                    P[1,1]=cov
                    if elapsed>=window:
                        I=info;rhs+=cross;S.fill(0.);elapsed=0.
                else:
                    K=U/(H@U+Reff)
                    x+=K*v
                    A=np.eye(3)-np.outer(K,H)
                    P=A@P@A.T+np.outer(K,K)*Reff
                    cov=P[1,1]
                a=np.exp(-dur/5.)
                var=a*var+(1-a)*min(9*max(noise**2,var),v*v)
        result.append([*x,cov,info,elapsed])
    out=np.asarray(result)
    if mode=='schur_k':out[:,0]=np.nan_to_num(o['old'])
    return out
def config(o,modes=MODES):
    result=[]
    for mode in modes:
        x=solve(o,mode)
        result.append((mode,AdaptiveTurn(x[:,1],x[:,0]-np.nan_to_num(o['old']),True)))
    return result
