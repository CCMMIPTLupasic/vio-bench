"""Soft membership conditional on KLT motions and an inertially validated choice."""

import numpy as np
from scipy.spatial import cKDTree
from mixture import norm, density, design
from pipeline import fb, pair


def normalize(x):
    return x / x.sum(-1, keepdims=True)


def evidence(o, K, R, t, fxB, sd=0.5):
    """Student predictive density. Propagate disparity noise along predicted parallax."""
    f = np.diag(K)[:2]
    c = K[:2, 2]
    q = np.c_[(o[:, :2] - c) / f, np.ones(len(o))] @ R.T
    out = []
    for step in t:
        y = q + o[:, 4, None] * step
        z = np.maximum(y[:, 2:], 0.05)
        uv = y[:, :2] / z
        e = uv * f + c - o[:, 2:4]
        u = (step[:2] - uv * step[2]) * f / z * (sd / fxB)
        det = 1 + (u * u).sum(1)
        e2 = (e * e).sum(1) - (e * u).sum(1) ** 2 / det
        out.append(
            np.where(y[:, 2] > 0.05, density(np.maximum(e2, 0)) / np.sqrt(det), 0)
        )
    # Broad failure component with a ten pixel scale around zero flow.
    failure = density(norm(o[:, 2:4] - o[:, :2]) ** 2 / 100) / 100
    return np.column_stack(out + [failure])


def neighborhood(o, short, votes, prior, radius=40):
    d, j = cKDTree(short[:, :2]).query(o[:, :2], k=12, distance_upper_bound=radius)
    # Omit near duplicates. Cap the total votes to limit correlated evidence.
    w = np.where(d >= 8, np.exp(-0.5 * (d / (radius / 2)) ** 2), 0)
    w /= np.maximum(1, w.sum(1, keepdims=True) / 4)
    agg = (w[:, :, None] * votes[np.minimum(j, len(short) - 1)]).sum(1)
    return normalize(2 * prior + agg), w.sum(1)


def modes(a, k, i, pick):
    if pick < 0:
        return None
    x = k["x"][i, [pick, 1 - pick]]
    return x[np.isfinite(x[:, 0])] - a["R"][i] @ a["lever"] + a["lever"]


def infer(n, a, i, t, o, history=None, radius=40):
    K = a["K"]
    R = a["R"][i]
    short = pair(a, i)
    pi = np.r_[np.full(len(t), 0.9 / len(t)), 0.1]
    L = evidence(o, K, R, t, fb(n))
    s = normalize(evidence(short, K, R, t, fb(n)) * pi)
    local, num = neighborhood(o, short, s, pi, radius)
    now = normalize(L * pi)
    area = normalize(L * local)
    if history is None:
        history = np.broadcast_to(pi, L.shape)
    # The forecast mixes prior and observation, avoiding a product of correlated votes.
    rec = normalize(L * (0.4 * pi + 0.6 * history))
    joint = normalize(L * (0.4 * local + 0.6 * history))
    global_prior = normalize(2 * pi + 4 * s.mean(0))
    return dict(
        global_vote=normalize(L * global_prior),
        now=now,
        area=area,
        rec=rec,
        joint=joint,
        prior=local,
        neighbors=num,
        exact=normalize(evidence(o, K, R, t, fb(n), sd=0) * pi),
    )


def solve(o, K, R, w, init):
    # Same robust objective, same initial state for all weight comparisons.
    A, b = design(o, K, R, 1e15)
    t = np.array(init)
    for _ in range(12):
        e = norm(A @ t - b)
        alpha = w / (1 + (e / 1.5) ** 2)
        H = np.einsum("nij,nik,n->jk", A, A, alpha)
        t = np.linalg.solve(
            H + np.eye(3) * 1e-10, np.einsum("nij,ni,n->j", A, b, alpha)
        )
    return t


def previous(ids, history, m):
    pi = np.r_[np.full(m, 0.9 / m), 0.1]
    return np.array(
        [history.get(j, pi) if len(history.get(j, pi)) == m + 1 else pi for j in ids]
    )
