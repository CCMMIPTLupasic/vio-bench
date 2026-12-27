"""Stereo transfer using rotation and translation direction alone. No metric pose input."""

import numpy as np
from scipy.spatial.transform import Rotation
from tools.native_joint.motion_bias import integrate
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve

SIDE = 96
NAMES = ["point", "region", "joint", "placebo", "constant"]


def norm(x):
    return np.linalg.norm(x, axis=1)


def dot(a, b):
    return np.sum(a * b, 1)


def factor(u, v, full=False):
    # q=R ray_source, v=ray_target. q + lambda*T = alpha*v.
    # Estimate T by robust fitting to epipolar planes. The sign of T cancels.
    h = np.cross(u, v)
    w = 1 / np.maximum(0.01, norm(h)) ** 2
    for _ in range(3):
        ev, U = np.linalg.eigh(np.einsum("ij,ik,i->jk", h, h, w))
        t = U[:, 0]
        perp = norm(np.cross(v, t))
        err = abs(np.einsum("ij,j->i", h, t)) / np.maximum(1.0e-6, perp)
        w = 1 / (np.maximum(0.01, norm(h)) ** 2 * (1 + (err / 0.003) ** 2))
    q = np.cross(u, t)
    b = np.cross(v, t)
    a = dot(q, b) / np.maximum(1.0e-10, dot(b, b))
    good = (
        (perp > 0.11)
        & (err < 0.004)
        & (a > 0.4)
        & (a < 2.5)
        & (ev[1] > 5 * ev[0])
        & (ev[1] > 0.8)
    )
    if full:
        return a, good, dot(a[:, None] * v - u, np.broadcast_to(t, u.shape)), perp
    return a, good


def geometry(s, t, uv, K, R):
    def rays(x):
        return np.c_[(x - K[:2, 2]) / np.diag(K)[:2], np.ones(len(x))]

    u = rays(uv[:, :2])
    v = rays(uv[:, 2:])
    a = np.ones(len(u))
    good = np.zeros(len(u), bool)
    key = s * 100000 + t
    for k in np.unique(key):
        ix = np.flatnonzero(key == k)
        if len(ix) < 10:
            continue
        rel = R[t[ix[0]]].inv() * R[s[ix[0]]]
        a[ix], good[ix] = factor(rel.apply(u[ix]), v[ix])
    return a, good


def region_id(frame, xy):
    i, j = (xy // SIDE).astype(int).T
    return frame * 1000 + i + 32 * j


def solve_fields(ids, src, dst, a, y, include_point):
    # Unknown residual offsets of the two regions. The optional point term
    # is shared by all observations from the same reference pixel.
    keys, rev = np.unique(np.r_[src, dst], return_inverse=True)
    n = len(a)
    k = np.arange(n)
    ix = np.unique(ids, return_inverse=True)[1]
    cols = [rev[:n], rev[n:]]
    vals = [np.ones(n), -a]
    prior = np.full(len(keys), 0.25**-2)
    if include_point:
        cols.append(len(keys) + ix)
        vals.append(np.ones(n))
        prior = np.r_[prior, np.full(ix.max() + 1, 0.5**-2)]
    J = coo_matrix(
        (np.concatenate(vals), (np.tile(k, len(cols)), np.concatenate(cols))),
        shape=(n, len(prior)),
    ).tocsr()
    base = 0.25 * (a * a + (0 if include_point else 1)) + 0.08**2
    err = y
    for _ in range(4):
        w = 1 / (base + (err / 1.5) ** 2)
        H = J.T.multiply(w)
        b = spsolve((H @ J + eye(len(prior)).multiply(prior)).tocsc(), H @ y)
        err = y - J @ b
    return keys, b[: len(keys)], b[len(keys) :]


def estimate(s, t, uv, ids, ds, dt, a, valid):
    # Delta is added to the already calibrated source disparity.
    out = np.zeros((len(ds), len(NAMES)))
    use = valid & (dt > 0) & (ds > 0)
    if use.sum() < 5:
        return out
    src = region_id(s, uv[:, :2])
    dst = region_id(t, uv[:, 2:])
    d, inv = np.unique(ids[use], return_inverse=True)
    allid = np.searchsorted(d, ids)
    linked = np.isin(ids, d)
    r = a[use]
    y = r * dt[use] - ds[use]
    h = 1 - r
    const = 0.0
    for _ in range(4):
        w = 1 / (0.25 * (1 + r * r) + ((y - h * const) / 1.5) ** 2)
        const = np.sum(w * h * y) / (4 + np.sum(w * h * h))
    out[:, 4] = const
    pred = 0.0
    for _ in range(4):
        w = 1 / (0.25 * r * r + 0.08**2 + ((y - pred) / 1.5) ** 2)
        point = np.bincount(inv, w * y) / (4 + np.bincount(inv, w))
        pred = point[inv]
    out[linked, 0] = point[allid[linked]]
    for j in (1, 2, 3):
        p, q = src.copy(), dst.copy()
        if j == 3:
            # Negative control: permute region assignments within each frame,
            # keeping repeated appearances of an identical pixel together.
            rng = np.random.default_rng(20261223)
            for tm in np.unique(np.r_[s, t]):
                mask = s == tm
                at = t == tm
                coords = np.vstack((uv[mask, :2], uv[at, 2:]))
                keys, ix = np.unique(coords, axis=0, return_inverse=True)
                values = rng.permutation(region_id(tm, keys))[ix]
                p[mask] = values[: mask.sum()]
                q[at] = values[mask.sum() :]
        keys, b, local = solve_fields(ids[use], p[use], q[use], r, y, j != 1)
        avail = np.isin(p, keys)
        out[avail, j] = b[np.searchsorted(keys, p[avail])]
        if j != 1:
            out[linked, j] += local[allid[linked]]
    return np.clip(out, -1, 1)


def packet(o, dt, fb, K, R):
    s, t = o[:, :2].astype(int).T
    ids = np.unique(o[:, [0, 2, 3]], axis=0, return_inverse=True)[1]
    a, good = geometry(s, t, o[:, 2:6], K, R)
    return estimate(s, t, o[:, 2:6], ids, o[:, 6] * fb, dt, a, good)
