"""Fresh auxiliary motion estimated without poses, reference errors or central depth."""

import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probe import fit, integrate


def support(a):
    P, o = a["points"], a["obs"]
    f = a["K"][0, 0]
    c = a["K"][:2, 2]
    g = integrate(a["time"], a["stamps"], a["rates"]) * Rotation.from_matrix(
        a["T"][:3, :3]
    )
    pos = a["target"] - c
    table = np.full((len(P), len(g)), -1, int)
    table[a["id"], a["t"]] = np.arange(len(pos))
    j = np.flatnonzero((a["age"] >= 3) & (a["age"] <= 9) & (a["rho"] > 0))
    t = a["t"][j]
    s = (t - 1) // 2 * 2
    i = table[a["id"][j], s]
    assert np.all(i >= 0) and np.all(a["id"][i] == a["id"][j])
    assert np.all(P[a["id"][j], 4] > 0)
    aux = P[o[:, 0].astype(int)]
    pool = (aux[:, 4] == 0) & (aux[:, 3] > 0)
    z = np.full((len(j), 8), np.nan)
    for end in np.unique(t):
        m = np.flatnonzero(t == end)
        start = s[m[0]]
        use = np.flatnonzero(pool & (aux[:, 0] == start) & (o[:, 1] == end))
        if len(use) < 5:
            continue
        X = aux[use, 1:3] - c
        Y = o[use, 2:4] - c
        rot = g[end].inv() * g[start]
        ray = lambda x: rot.apply(np.c_[x / f, np.ones(len(x))])
        W = ray(X)
        A = np.broadcast_to(np.eye(2), (len(X), 2, 2))
        A = (
            np.concatenate([A, -Y[:, :, None] / f], axis=2)
            * f
            * aux[use, 3, None, None]
        )
        b = Y * W[:, 2:] - W[:, :2] * f
        dist = np.linalg.norm(pos[i[m], None] - X, axis=2)
        near = dist
        k = np.minimum((near <= 60).sum(1), 16)
        keep = k >= 5
        if not keep.any():
            continue
        m, dist, k, near = m[keep], dist[keep], k[keep], near[keep]
        center = ray(pos[i[m]])
        for l, D in enumerate([near, dist]):
            idx = D.argsort(1)[:, :16]
            valid = np.arange(idx.shape[1]) < k[:, None]
            if l == 1:
                idx = np.arange(len(X))[None, :]
                valid = np.ones_like(idx, dtype=bool)
            v, scatter = fit(A[idx], b[idx], valid)
            h = v[:, :2] * center[:, 2:] - v[:, 2:] * center[:, :2]
            N = (
                h[:, ::-1]
                * [1, -1]
                / np.maximum(1e-10, np.linalg.norm(h, axis=1, keepdims=True))
            )
            e = ((pos[j[m]] - f * center[:, :2] / center[:, 2:]) * N).sum(1)
            z[m, l * 4 : l * 4 + 4] = np.c_[
                np.broadcast_to(scatter, e.shape), abs(e), e[:, None] * N
            ]

    out = np.full((len(pos), 8), np.nan)
    out[j] = z
    assert np.all(np.isfinite(out).all(1) == np.isfinite(out).any(1))
    return out
