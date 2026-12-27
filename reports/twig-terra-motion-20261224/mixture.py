"""Soft transition probabilities across competing translation peaks."""

import numpy as np
from scipy.special import logsumexp


class MotionMixture:
    def __init__(self):
        self.velocity = None

    def step(self, bank, R, dt):
        if not dt > 0:
            raise ValueError("Nonpositive frame interval")
        if not np.any(bank[:, 3] > 0):
            if self.velocity is not None:
                self.velocity = self.velocity @ R
                self.elapsed += dt
            return np.zeros(12)
        v = bank[:, :3] / dt
        # Nearby structures have systematically more support when overlap is high.
        # Temper spatial scores and normalise changes between different scenes.
        s = bank[:, 3]
        evidence = 6 * (s - s.max()) / (4.0 + s.max())
        if self.velocity is not None:
            e = v[None, :, :] - self.velocity[:, None, :]
            scale2 = (0.25 * (self.elapsed + dt) / 2) ** 2 + 0.02**2 * (
                1 / self.elapsed**2 + 1 / dt**2
            )
            trans = -3.0 * np.log1p(np.sum(e * e, axis=2) / (3 * scale2))
            evidence += logsumexp(self.logp[:, None] + trans, axis=0)
        self.logp = evidence - logsumexp(evidence)
        self.velocity = v @ R
        self.elapsed = dt
        weight = np.exp(self.logp)
        mu = weight @ bank[:, :3]
        diff = bank[:, :3] - mu
        C = (diff.T * weight) @ diff + np.eye(3) * 0.022**2
        W = np.linalg.inv(np.linalg.cholesky(C)) * s.max() / (s.max() + 4.0)
        return np.r_[mu, W.ravel()]


def mixture(bank, rot, times):
    f = MotionMixture()
    return np.array([f.step(b, r, dt) for b, r, dt in zip(bank, rot, np.diff(times))])


def delayed(bank, rot, times, lag=3, bridge=False, lengths=None):
    """Fixed-lag sum-product with missed detections spanning 1-3 intervals."""
    from tools.native_joint.depth_motion import DepthMotion

    f = DepthMotion(lag=lag, bridge=bridge)
    out = []
    for i, b in enumerate(bank):
        result = f.push(
            times[i], times[i + 1], rot[i], b, None if lengths is None else lengths[i]
        )
        if result is not None:
            out.append(result[1])
    out.extend(row for _, row in f.flush())
    return np.asarray(out).reshape(-1, 12)
