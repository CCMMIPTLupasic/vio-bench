"""Smooth controls on the previous triplet's auxiliary calibration."""
from functools import lru_cache

import numpy as np
from scipy.special import ndtr
from .disparity_bias import DisparityBias


@lru_cache(None)
def rule(order):
    z,w = np.polynomial.hermite.hermgauss(order)
    grid = np.stack(np.meshgrid(z,z),axis=-1).reshape(-1,2)
    return np.sqrt(2)*grid,np.outer(w,w).ravel()/np.pi


class SoftDisparity(DisparityBias):
    def __init__(self, fb, width, method, order=24):
        super().__init__(fb, width, 'apply')
        self.method, self.order = method,order

    def common(self,K):
        x=(np.array([-.5,self.width-.5])-K[0,2])/K[0,0]
        A=np.column_stack([np.ones(2),x])
        mean=A @ self.theta
        if self.method=='expect':
            grid,weight=rule(self.order)
            errors=mean + grid @ (A @ np.linalg.cholesky(self.cov)).T
            common=np.clip(0.,errors.min(axis=1),errors.max(axis=1))
            return float(weight@common)
        if self.method=='sign':
            # P(both positive) minus P(both negative), exact even for correlated endpoints.
            z=mean/np.sqrt(np.diag(A@self.cov@A.T))
            return float(abs(self.theta[0])*(ndtr(z).sum()-1.))
        if self.method=='shrink':
            # Keep the original spatial constraint and attenuate uncertain proposals.
            q=super().common(K)
            var=np.max(np.diag(A@self.cov@A.T))
            return float(q**3/(q*q+var))
        raise ValueError(self.method)
