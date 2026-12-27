"""Causal linear-Gaussian model bank for systematic gyro minus reference disagreement."""
import numpy as np
from scipy.special import logsumexp

class AccumulatedError:
    """Track [offset (deg/s), gain error, integrated error (deg)] in each hypothesis."""
    def __init__(self,prior):
        self.walk=np.r_[0.,2.**(-np.arange(12))]
        self.scatter=np.array(prior['narrow'])
        self.noise=prior['variance']
        self.cov=np.zeros((len(self.walk),3,3))
        self.cov[:,:2,:2]=self.scatter
        self.mean=np.zeros((len(self.walk),3))
        self.log_weights=np.zeros(len(self.walk))
        self.previous=0.

    def advance(self,dt,turn,discrepancy,influence,moving):
        """Pass angles in radians. Return incremental correction to subtract, also radians."""
        h=np.array([1.,np.rad2deg(turn)/dt,0.])
        A=np.eye(3)
        A[2]+=dt*influence*h
        self.cov[:,:2,:2]+=dt*self.walk[:,None,None]*self.scatter
        self.cov=A@self.cov@A.T
        self.mean=self.mean@A.T
        if moving:
            err=np.rad2deg(discrepancy)/dt-self.mean@h
            cross=self.cov@h
            variance=cross@h+self.noise
            self.log_weights-=.5*(np.log(variance)+err**2/variance)
            self.log_weights-=logsumexp(self.log_weights)
            self.mean+=cross*(err/variance)[:,None]
            self.cov-=np.einsum('ij,ik,i->ijk',cross,cross,1./variance)
        now=np.exp(self.log_weights)@self.mean[:,2]
        diff=now-self.previous
        self.previous=now
        return np.deg2rad(diff)
