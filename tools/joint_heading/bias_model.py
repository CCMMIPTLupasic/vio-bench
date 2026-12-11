"""Explicit body-bias parameterizations for raw-factor calibration ablations."""
import numpy as np


class BiasLayout:
    def __init__(self,cfg,frames,axis,times=None,dynamics=None):
        axis=np.asarray(axis,float)
        if frames<2 or axis.shape!=(3,) or not np.isfinite(axis).all() or abs(np.linalg.norm(axis)-1)>1e-6:
            raise ValueError('Unit heading axis and at least two frames required')
        self.mean=np.asarray(cfg.bias_prior_mean,float)
        self.model=cfg.bias_model
        temporal=self.model in ('random_walk','smooth','dynamics')
        self.size=3*frames if temporal else 3 if self.model=='constant' else 1
        self.basis=np.zeros((frames,3,self.size))
        if temporal:
            for k in range(frames):self.basis[k,:,3*k:3*k+3]=np.eye(3)
            self.common_map=np.tile(np.eye(3),(frames,1))
        elif self.model=='constant':
            self.basis[:]=np.eye(3);self.common_map=np.eye(3)
        else:
            self.basis[:,:,0]=axis;self.common_map=np.ones((1,1))
        self.common_basis=self.basis[0]@self.common_map
        if self.model=='heading':
            used=np.abs(axis)>1e-12
            a=(-cfg.bias_bound_rad_s-self.mean[used])/axis[used]
            b=(cfg.bias_bound_rad_s-self.mean[used])/axis[used]
            self.lower=np.array([np.minimum(a,b).max()]);self.upper=np.array([np.maximum(a,b).min()])
        else:
            count=frames if temporal else 1
            self.lower=np.tile(-cfg.bias_bound_rad_s-self.mean,count)
            self.upper=np.tile(cfg.bias_bound_rad_s-self.mean,count)
        self.target=np.zeros(self.size)
        if temporal:
            t=np.arange(frames,dtype=float) if times is None else np.asarray(times,float)
            if t.shape!=(frames,) or not np.isfinite(t).all() or np.any(np.diff(t)<=0):raise ValueError('Increasing bias node times required')
            if self.model=='smooth':
                from scipy.linalg import cholesky,solve_triangular
                from .metric_inertial import smooth_bias_covariance
                C=smooth_bias_covariance(t,cfg.bias_prior_sigma,cfg.bias_rate_sigma,cfg.bias_rate_walk,cfg.bias_walk)
                self.prior=np.kron(solve_triangular(cholesky(C,lower=True),np.eye(frames),lower=True),np.eye(3))
            else:
                self.prior=np.zeros((self.size,self.size));self.prior[:3,:3]=np.eye(3)/cfg.bias_prior_sigma
                for k,dt in enumerate(np.diff(t)):
                    F=np.eye(3);d=np.zeros(3);W=np.eye(3)/(cfg.bias_walk*np.sqrt(dt));r=3*(k+1)
                    if self.model=='dynamics':
                        from .metric_inertial import affine_transition
                        if dynamics is None:raise ValueError('Exported bias dynamics required')
                        F,d,C=affine_transition(dynamics['bias_dynamics_A'][k],dynamics['bias_dynamics_c'][k],dynamics['bias_dynamics_Q'][k],dt)
                        W=np.linalg.inv(np.linalg.cholesky(C))
                    self.prior[r:r+3,3*k:3*k+3]=-W@F;self.prior[r:r+3,3*k+3:3*k+6]=W
                    self.target[r:r+3]=W@(d-(np.eye(3)-F)@self.mean)
        else:self.prior=np.eye(self.size)/cfg.bias_prior_sigma

    def decode(self,correction):
        correction=np.asarray(correction,float)
        if correction.shape!=(self.size,):raise ValueError('Bias parameter dimension mismatch')
        return self.mean+np.einsum('fij,j->fi',self.basis,correction,optimize=False)

    def columns(self,frame):return np.flatnonzero(np.any(self.basis[frame]!=0,axis=0))
