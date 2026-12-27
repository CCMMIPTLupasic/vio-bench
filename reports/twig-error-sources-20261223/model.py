"""Soft evidence for a disparity correction, tracking error or shared residual."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import softmax


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rays(x, K):
    return np.c_[(x - K[:2, 2]) / np.diag(K)[:2], np.ones(len(x))]


def compose(a, s, h):
    R = np.tile(np.eye(3), (len(s), 1, 1))
    t = np.zeros((len(s), 3))
    for j in range(h):
        r = a["R"][s + j]
        R = np.einsum("nij,njk->nik", r, R)
        t = np.einsum("nij,nj->ni", r, t) + a["t"][s + j]
    return R, t


def project(q, t, d, K, fb):
    p = q + t * (d / fb)[:, None]
    z = np.maximum(0.05, p[:, 2:])
    f = np.diag(K)[:2]
    pred = p[:, :2] / z * f + K[:2, 2]
    J = (t[:, :2] - p[:, :2] / z * t[:, 2:]) * f / (fb * z)
    return pred, J, p[:, 2]


def batch(a, h):
    ids = np.flatnonzero((a["disparity"] > 0) & np.isfinite(a["xy"][:, h, 0]))
    b = a["start"][ids]
    R, t = compose(a, b, h)
    u = a["xy"][ids, 0]
    q = np.einsum("nij,nj->ni", R, rays(u, a["K"]))
    fb = float(a["fb"])
    d = a["disparity"][ids]
    # Convert repeated target disparities to the birth frame.
    reps = []
    for j in range(1, h + 1):
        r, v = compose(a, b, j)
        qz = np.einsum("ni,ni->n", r[:, 2], rays(u, a["K"]))
        dp = a["repeat"][ids, j]
        den = 1 - dp * v[:, 2] / fb
        reps.append(np.where(den > 0.1, dp * qz / np.maximum(0.1, den), np.nan))
    rep = np.array(reps).T
    ok = np.isfinite(rep).any(1)
    med = np.full(len(ids), np.nan)
    med[ok] = np.nanmedian(rep[ok], 1)
    return dict(
        ids=ids,
        b=b,
        u=u,
        y=a["xy"][ids, h],
        direct=a["direct"][ids, h],
        q=q,
        t=t,
        d=d,
        rep=med,
        K=a["K"],
        fb=fb,
        main=a["main"][ids],
    )


def neighbors(u, b, e, scale=1.0):
    # Leave-one-out, no labels. Nearby points can corroborate an offset
    # without agreeing on its amplitude. Do not count near-duplicate patches.
    ans = np.zeros(len(u))
    for k in np.unique(b):
        ix = np.flatnonzero(b == k)
        dist, j = cKDTree(u[ix]).query(
            u[ix], k=min(20, len(ix)), distance_upper_bound=60
        )
        if len(ix) < 2:
            continue
        w = np.exp(-0.5 * (dist / 32) ** 2) * (dist >= 8)
        v = e[ix]
        vec = v / np.sqrt((2 * scale) ** 2 + norm(v)[:, None] ** 2)
        other = vec[np.minimum(j, len(ix) - 1)]
        dot = np.einsum("ni,nki->nk", vec, other)
        ans[ix] = (w * dot).sum(1) / (1 + w.sum(1))
    return ans


def estimate(z, rep=True, direct=True, spatial=True):
    pred, J, depth = project(z["q"], z["t"], z["d"], z["K"], z["fb"])
    err = z["y"] - pred
    # Linear Gaussian comparison: e = J delta_d + offset + noise.
    # The other measurements are optional and used with fixed noise floors.
    n = len(err)
    A = np.tile(np.eye(3), (n, 1, 1))
    eye = np.tile(np.eye(2), (n, 1, 1))
    B = np.concatenate((J[:, :, None], eye), 2)
    X = np.concatenate((B, A), axis=1)
    y = np.c_[err, z["rep"] - z["d"], z["y"] - z["direct"]]
    weights = np.isfinite(y) * np.array(
        [1.0, 1.0, float(rep) / 0.65**2, float(direct) / 0.8**2, float(direct) / 0.8**2]
    )
    y = np.nan_to_num(y)
    H = np.einsum("nki,nk,nkj->nij", X, weights, X)
    g = np.einsum("nki,nk,nk->ni", X, weights, y)
    # Baseline, broad depth error, broad tracking error, both.
    variances = (
        np.array([[0.5, 0.4, 0.4], [2.5, 0.4, 0.4], [0.5, 4.0, 4.0], [2.5, 4.0, 4.0]])
        ** 2
    )
    P = H[:, None] + np.eye(3)[None, None] / variances[None, :, None, :]
    mu = np.linalg.solve(P, g[:, None, :, None])[..., 0]
    score = 0.5 * (
        np.einsum("nki,ni->nk", mu, g)
        - np.linalg.slogdet(P)[1]
        - np.log(variances).sum(1)
    )
    w = softmax(score + np.log([0.60, 0.15, 0.20, 0.05]), axis=1)
    correction = np.einsum("nk,nki->ni", w, mu)
    share = neighbors(z["u"], z["b"], err) if spatial else np.zeros(n)
    return dict(
        pred=pred,
        J=J,
        e=err,
        depth=depth,
        pD=w[:, 1] + w[:, 3],
        pT=w[:, 2] + w[:, 3],
        both=w[:, 3],
        delta=correction[:, 0],
        offset=correction[:, 1:],
        share=share,
    )
