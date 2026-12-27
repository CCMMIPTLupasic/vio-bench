"""Experimental stereo residuals in the TWIG Observer local posterior."""
import numpy as np
from .joint_packet import _vision


class JointDisparity:
    def __init__(self, fb, mode):
        if mode not in ('local', 'joint', 'reset', 'offset', 'shared'):
            raise ValueError(mode)
        self.mode = mode
        self.fb = fb
        self.dim = {'offset':1, 'local':0}.get(mode,2)
        self.mu = np.zeros(self.dim)
        self.cov = np.eye(self.dim)*.25
        self.history = []
        self.invalid = self.attempts = 0

    def basis(self, rows, K):
        x = (rows[:, 2]-K[0, 2])/K[0, 0]
        return np.column_stack([np.ones(len(rows)), x])[:, :self.dim]

    def predict(self, rows, K):
        if not self.dim:
            return rows
        out = rows.copy()
        out[:, 6] -= np.einsum('ij,j->i', self.basis(rows, K), self.mu)/self.fb
        valid = np.isfinite(out[:, 6]) & (out[:, 6] > 0)
        self.invalid += int((~valid).sum())
        return out[valid]

    def augment(self, p, rows, K, T, gain, noise, r, H, prior, rhs):
        self.attempts += 1
        # Exact derivative of the unwhitened residual w.r.t. a common additive bias.
        infinite = rows.copy()
        infinite[:, 6] = 0.
        derivative = (_vision(p, infinite, K, T, gain)[0] -
                      _vision(p, rows, K, T, gain)[0])/(rows[:, 6:7]*self.fb)
        if self.dim:
            J = derivative[:, :, None]*self.basis(rows, K)[:, None, :]
            H = np.concatenate((H, J), axis=2)
            prior = np.pad(prior, ((0,self.dim), (0,self.dim)))
            prior[10:,10:] = np.linalg.inv(self.cov)
            rhs = np.pad(rhs,(0,self.dim))
        if self.mode != 'shared':
            # Integrate out the independent per-match disparity error.
            mag = np.linalg.norm(derivative,axis=1)
            u = derivative/np.maximum(mag[:,None], 1.e-12)
            shrink = 1.-1./np.hypot(1.,mag*.5/noise.pixel)
            W = np.eye(2)-shrink[:,None,None]*u[:,:,None]*u[:,None,:]
            H = W @ H
            r = (W @ r[:,:,None])[:,:,0]
        return r, H, prior, rhs

    def marginalize(self, x, normal, out):
        # Schur complement preserves coupling in the covariance used by the velocity window.
        if self.dim:
            cross = normal[:10,10:]
            out[:] = normal[:10,:10]-cross @ np.linalg.solve(normal[10:,10:],cross.T)
            cov = np.linalg.inv(normal)
            self.proposal = self.mu + x[10:], cov[10:,10:]
            self.corr = cov[9,10]/np.sqrt(cov[9,9]*cov[10,10])
        else:
            out[:] = normal
            self.proposal = self.mu, self.cov
            self.corr = 0.

    def accept(self):
        mu,cov = self.proposal
        if self.dim:
            np.linalg.cholesky(cov)
        self.history.append([*mu,*np.sqrt(np.diag(cov)),self.corr])
        if self.mode != 'reset':
            self.mu,self.cov = mu,cov
