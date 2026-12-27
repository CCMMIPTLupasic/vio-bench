"""Experimental causal scale state for TWIG Observer's frozen velocity solver.

The extra latent b is the common fractional *correction* to apply to visual
steps in this window. A positive correction lengthens underestimated steps.
"""
from collections import deque
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
from tools.native_joint import velocity_window as vw

@dataclass(frozen=True)
class Config:
    sigma: float = .03
    tau: float = 30.0  # 0 = window only, infinity = constant
    def __post_init__(self):
        if not (np.isfinite(self.sigma) and self.sigma>0 and self.tau>=0):
            raise ValueError('invalid scale prior')

def with_prior(node, covariance, gain):
    # For r = [theta, s-b], this is the fourth column of the precision.
    node.scale_col = np.linalg.inv(vw._prior(covariance,gain))[:,3]
    return node

def marginal(nodes,pairs):
    """Eliminate all other unknowns; x(b) = x0 + slope*b, cost = I*b² - 2*h*b + c."""
    n=len(nodes)
    A=np.stack([m for m,_ in pairs])
    b=np.stack([r for _,r in pairs])
    diag=np.stack([node.normal for node in nodes])
    diag[:-1]+=A[:,:7,:7]
    diag[1:]+=A[:,7:14,7:14]
    lower=A[:,7:14,:7]
    band=np.zeros((14,7*n))
    col=7*np.arange(n)
    band[(vw._ROW-vw._COL)[:,None],vw._COL[:,None]+col]=diag[:,vw._ROW,vw._COL].T
    band[(7+vw._LROW-vw._LCOL)[:,None],vw._LCOL[:,None]+col[:-1]]=lower[:,vw._LROW,vw._LCOL].T
    # Columns 0:9 couple the local states to gravity and two IMU biases.
    # Columns 9 and 10 hold the RHS and the sensitivity to b.
    U=np.zeros((n,7,11))
    U[:-1,:,:9]+=A[:,:7,14:]; U[1:,:,:9]+=A[:,7:14,14:]
    U[:-1,:,9]+=b[:,:7]; U[1:,:,9]+=b[:,7:14]
    U[:,:4,10]=np.stack([node.scale_col for node in nodes])
    scalar=U[:,3,10].sum()
    U=U.reshape(7*n,11)
    chol=cholesky_banded(band,lower=True)
    X=cho_solve_banded((chol,True),U)
    elim=vw._mul(U[:,:9].T,X)
    shared=A[:,14:,14:].sum(0)+vw._SHARED-elim[:,:9]
    rhs=-elim[:,9:].copy()
    rhs[:,0]+=b[:,14:].sum(0)
    common=np.linalg.solve(shared,rhs)
    out=X[:,9:]-vw._mul(X[:,:9],common)
    h,projected=np.einsum('i,ij->j',U[:,10],out)
    info=scalar-projected
    if not np.isfinite(info) or info < -1e-7*scalar:raise ArithmeticError(info)
    path=out.reshape(n,7,2)
    return path[:,:,0],path[:,:,1],max(0.,info),h

class SlowBias:
    """Only reuse the last posterior whose entire window precedes this one."""
    def __init__(self,cfg):
        self.cfg=cfg
        self.history=deque()
        self.trace=[]
    def solve(self,nodes,pairs):
        start,end=nodes[0].time,nodes[-1].time
        x,d,I,h=marginal(nodes,pairs)
        if self.history and end<=self.history[-1][0]:raise ValueError('noncausal window')
        if self.history and self.history[-1][0]<start:self.history.clear()
        while len(self.history)>1 and self.history[1][0]<start:self.history.popleft()
        var0=self.cfg.sigma**2
        mu,var,used=0.,var0,np.nan
        if self.cfg.tau and self.history and self.history[0][0]<start:
            used,m,v=self.history[0]
            rho=np.exp(-(end-used)/self.cfg.tau)
            mu,var=rho*m,rho*rho*v+(1-rho*rho)*var0
        posterior_var=1./(1./var+I)
        correction=posterior_var*(mu/var+h)
        if not np.isfinite(correction):raise ArithmeticError('non-finite correction')
        self.history.append((end,correction,posterior_var))
        updated=x+correction*d
        self.trace.append([start,end,used,mu,correction,np.sqrt(posterior_var),I,h,x[-1,3],updated[-1,3]])
        return updated
