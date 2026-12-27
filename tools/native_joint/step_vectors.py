"""Soft corrections to a pair of TWIG body displacements, in world axes."""

import numpy as np


def basis(steps, gain, mode):
    """Return (edge, xyz, parameter) Jacobian for unit-normal increments.

    The common gain already spans the stacked pair of body displacements.
    One orthogonal axis exchanges length between them. The other four axes
    perturb their directions. Do not invent a heading for a stationary edge.
    """
    if mode not in ("split", "vector", "endpoint"):
        raise ValueError("Expected split, vector or endpoint")
    lengths = np.linalg.norm(steps, axis=1)
    if lengths.min() < 1.0e-8:
        return None
    u = steps / lengths[:, None]
    span = np.linalg.norm(lengths)
    B = np.zeros((2, 3, 1 if mode == "split" else 5))
    B[:, :, 0] = u * np.array([lengths[1], -lengths[0]])[:, None] / span
    if mode != "split":
        for i, v in enumerate(u):
            a = np.eye(3)[np.argmin(np.abs(v))]
            a -= (v @ a) * v
            a /= np.linalg.norm(a)
            B[i, :, 1 + 2 * i] = a
            B[i, :, 2 + 2 * i] = np.cross(v, a)
    B *= np.hypot(0.001, 0.02 * gain * span / np.sqrt(2.0))
    if mode == "endpoint":
        # Penalize changing the net displacement more than shifting the
        # intermediate pose. Absorb the extra precision into the basis so
        # _solve still uses a unit prior and the same Schur complement.
        sigma = 0.1 * np.linalg.norm(B[:, :, 0])
        S = B.sum(axis=0) / sigma
        L = np.linalg.cholesky(np.eye(5) + S.T @ S)
        B = np.linalg.solve(L, B.reshape(6, -1).T).T.reshape(B.shape)
    return B


def marginal_information(normal):
    """Schur complement for the velocity window's original 10 variables."""
    cross = normal[:10, 10:]
    return normal[:10, :10] - cross @ np.linalg.solve(normal[10:, 10:], cross.T)
