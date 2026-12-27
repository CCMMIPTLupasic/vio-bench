"""One continuous velocity per visual mode after a local quadratic update with H0."""

import numpy as np
from proposals import norm


def refine(a, h0, beta=1.0, sigma=0.25):
    i, j = np.where(np.isfinite(a["E"]) & np.isfinite(h0[:, 0, None]))
    vals, Q = np.linalg.eigh(a["H"][i, j])
    vals = np.maximum(vals, 0) * beta
    u = a["v"][i, j]
    proj = np.einsum("nji,nj->ni", Q, h0[i] - u)
    d = np.zeros_like(proj)
    for it in range(10):
        w = 7 / (4 * sigma**2 + norm(proj - d) ** 2)
        d = proj * w[:, None] / (vals + w[:, None])
    v = a["v"].copy()
    v[i, j] = u + np.einsum("nij,nj->ni", Q, d)
    e = a["E"].copy()
    e[i, j] += 0.5 * (vals * d * d).sum(axis=1) / beta
    return dict(a, v=v, E=e, h0=h0)
