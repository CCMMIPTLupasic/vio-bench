import numpy as np


def factor(p, observations):
    """Robust length constraints. Return cost, whitened residual, IRLS Jacobian."""
    step = np.diff(p, axis=0)
    d = np.linalg.norm(step, axis=1)
    target, inv_sd = observations.T
    r = (d - target) * inv_sd
    cost = 2 * np.log1p(r * r / 4).sum()
    w = 1 / np.hypot(1.0, r / 2.0)
    grad = step * (w * inv_sd / np.maximum(d, 1.0e-10))[:, None]
    J = np.zeros((len(step), len(p), 6))
    i = np.arange(len(step))
    J[i, i, :3] = -grad
    J[i, i + 1, :3] = grad
    J = J[:, 1:].reshape(len(i), -1)
    return cost, w * r, np.pad(J, ((0, 0), (0, 3)))
