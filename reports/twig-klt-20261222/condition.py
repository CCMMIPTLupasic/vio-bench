"""Estimate gyro error conditional on correlated visual and pose residuals."""
import numpy as np
from scipy.special import logsumexp

class Conditional:
    def __init__(self, conf):
        s=np.asarray(conf['cov'])
        self.prec=np.linalg.inv(s[:,1:,1:])
        self.gain=-np.einsum('ij,ijk->ik',s[:,0,1:],self.prec)
        self.log=np.log(conf['prob'])+.5*np.linalg.slogdet(self.prec)[1]
    def __call__(self,*args):
        x=np.rad2deg(args)
        scores=self.log-.5*np.einsum('i,kij,j->k',x,self.prec,x)
        return np.deg2rad(np.exp(scores-logsumexp(scores)) @ (self.gain @ x))
