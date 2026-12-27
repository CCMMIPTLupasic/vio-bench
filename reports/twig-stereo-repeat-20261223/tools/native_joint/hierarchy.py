"""Correlated random effects within one three-pose TWIG solve."""

import numpy as np
from scipy.special import expit
from .likelihood import C, prepare

SIDE = 96


def cells(uv):
    mid = (uv[:, :2] + uv[:, 2:]) * 0.5
    x, y = np.floor(mid / SIDE).astype(int).T
    return x + 32 * y


def design(rows, shuffle=False):
    edges = rows[:, :2].min(1).astype(int)
    tile = cells(rows[:, 2:6])
    if shuffle:
        rng = np.random.default_rng(328)
        for k in (0, 1):
            tile[edges == k] = rng.permutation(tile[edges == k])
    ids = np.unique(tile + 1024 * edges, return_inverse=True)[1]
    return np.column_stack([np.eye(2)[edges], np.eye(ids.max() + 1)[ids]])


def parameters(mode, var):
    var = var.copy()
    if mode == "pair":
        var[:, 1] = 0.0
    elif mode == "tile":
        var[:, 0] = 0.0
    elif mode == "along":
        var[1, :] = 0.0
    elif mode == "cross":
        var[0, :] = 0.0
    elif mode == "zero":
        var[:] = 0.0
    elif mode not in ("both", "shuffle", "proportional", "tile_cross", "pair_cross"):
        raise ValueError(mode)
    if mode == "tile_cross":
        var[0, :] = 0.0
        var[:, 0] = 0.0
    if mode == "pair_cross":
        var[0, :] = 0.0
        var[:, 1] = 0.0
    return var


def conditional_precision(e, pi, small):
    # Latent offsets explain some of the unit marginal variance in each axis.
    # A broad observation adds C^2-1 to the independent variance only.
    large = small + C * C - 1
    logodds = np.log(pi) - np.log1p(-pi) + 0.5 * np.log(small / large).sum()
    delta = 1 / small - 1 / large
    gamma = expit(logodds + 0.5 * ((e * e) * delta).sum(1))
    return 1 / small - gamma[:, None] * delta


def eliminate(X, Z, w):
    # X=[H,r]. Schur complement of random effects with unit prior.
    wz = w[:, None] * Z
    K = np.eye(Z.shape[1]) + np.einsum("ni,nj->ij", Z, wz)
    U = np.einsum("ni,nj->ij", wz, X)
    M = np.linalg.solve(K, U)
    return np.einsum("ni,nj->ij", X, w[:, None] * X) - np.einsum("ni,nj->ij", U, M), M


def solve(model, rows, A, r, H, prior, rhs, weights, cap):
    mode, tab, var = model
    r, H, pi = prepare(("centre", tab), rows, A, r, H)
    V = parameters(mode, var)
    B = design(rows, mode == "shuffle")
    Z = [B * np.sqrt(np.r_[f, f, np.full(B.shape[1] - 2, t)]) for f, t in V]
    if mode == "proportional":
        # Follow the local derivative of gain, preserving RMS loading per pair.
        for j in (0, 1):
            sel = B[:, j] > 0
            h = H[sel, 0, 9]
            if len(h):
                Z[0][sel] *= (h / max(np.sqrt(np.mean(h * h)), 1.0e-10))[:, None]
    small = 1 - V.sum(1)
    X = np.concatenate((H, r[:, :, None]), axis=2)
    e = r.copy()
    for _ in range(5):
        w = conditional_precision(e, pi, small)
        if weights is not None:
            w *= weights[:, None]
        S = np.zeros((11, 11))
        back = []
        for d in (0, 1):
            s, m = eliminate(X[:, d, :], Z[d], w[:, d])
            S += s
            back.append(m)
        normal = prior + cap * S[:10, :10]
        x = np.linalg.solve(normal, rhs - cap * S[:10, 10])
        # Re-evaluate the independent noise conditional on both inferred offsets.
        y = np.r_[x, 1.0]
        e = r + H @ x
        for d in (0, 1):
            e[:, d] -= np.einsum("ij,j->i", Z[d], np.einsum("ij,j->i", back[d], y))
    assert np.isfinite(normal).all() and np.isfinite(x).all()
    return x, normal
