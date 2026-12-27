"""Frame-local predictive distributions. Never read a CoTracker destination here."""

import numpy as np
from scipy.spatial import cKDTree


def density(e, s=1.0):
    return (1 + (e**2).sum(-1) / (4 * s * s)) ** -3 / (2 * np.pi * s * s)


def motion(src, K, R, t):
    f = np.diag(K)[:2]
    c = K[:2, 2]
    q = np.c_[(src[:, :2] - c) / f, np.ones(len(src))] @ R.T
    r = q[:, None, :] + src[:, None, 2:3] * t
    return r[:, :, :2] / np.maximum(0.05, r[:, :, 2:]) * f + c - src[:, None, :2]


def normalize(x):
    return x / x.sum(-1, keepdims=True)


def free(yy, w, k):
    # Deterministic seeding followed by weighted Student location updates.
    row = np.arange(len(yy))
    if k == 1:
        mu = np.sum(yy * w[:, :, None], axis=1, keepdims=True) / np.maximum(
            1e-10, w.sum(1)[:, None, None]
        )
    else:
        mu, pi = free(yy, w, k - 1)
        strength = (
            density(yy[:, :, None, :] - mu[:, None, :, :]) * pi[:, None, :]
        ).sum(2)
        idx = (w / (0.0005 + strength)).argmax(1)
        mu = np.concatenate([mu, yy[row, idx, None]], axis=1)
    pi = np.full((len(yy), k), 1.0 / k)
    for _ in range(10):
        e = yy[:, :, None, :] - mu[:, None, :, :]
        p = normalize(pi[:, None, :] * density(e))
        a = w[:, :, None] * p
        pi = normalize(0.5 + a.sum(1))
        v = a / (4 + (e * e).sum(-1))
        mu = (v[:, :, :, None] * yy[:, :, None, :]).sum(1) / np.maximum(
            1e-10, v.sum(1)[:, :, None]
        )
    return mu, pi


def predict(a, radius=60, kmax=32):
    src = a["src"]
    s = a["short"]
    ref = motion(src, a["K"], a["R"], a["t"])
    short_ref = motion(s[:, [0, 1, 4]], a["K"], a["R"], a["t"])
    dist, ix = cKDTree(s[:, :2]).query(src[:, :2], k=kmax, distance_upper_bound=radius)
    ix = np.minimum(ix, len(s) - 1)
    w = np.where(
        (dist >= 8) & (dist < radius), np.exp(-0.5 * (dist / (radius * 0.6)) ** 2), 0
    )
    count = (w > 0).sum(1)
    obs = s[:, 2:4] - s[:, :2]
    near = obs[ix]
    output = {}

    def add(name, v, pi):
        output[name] = (v, pi)

    one = ref[:, :1]
    add("static", one, np.ones((len(src), 1)))
    add("global", ref, np.full((len(src), ref.shape[1]), 1.0 / ref.shape[1]))
    for k in [1, 2, 3]:
        v, pi = free(near, w, k)
        add("flow" + str(k), v, pi)
        v, pi = free(near - short_ref[ix, 0], w, k)
        add("res" + str(k), v + one, pi)
    # Confidence in each shared motion near a source, inferred from short tracks.
    score = density(obs[:, None, :] - short_ref)
    votes = normalize(score)
    pi = normalize(0.5 + (w[:, :, None] * votes[ix]).sum(1))
    add("shared", ref, pi)
    add("frame", ref, np.broadcast_to(normalize(0.5 + votes.sum(0)), pi.shape))
    # Keep one geometric field fixed, infer a free image motion in this disk.
    for name in ["static_free", "shared_free"]:
        k = 1 if name == "static_free" else ref.shape[1]
        fixed = score[ix, :k]
        idx = (w / (0.0005 + fixed.max(2))).argmax(1)
        mu = near[np.arange(len(src)), idx]
        pi = np.full((len(src), k + 1), 1.0 / (k + 1))
        for _ in range(10):
            e = near - mu[:, None, :]
            p = normalize(
                pi[:, None, :] * np.concatenate([fixed, density(e)[:, :, None]], axis=2)
            )
            z = p * w[:, :, None]
            pi = normalize(0.5 + z.sum(1))
            v = z[:, :, -1] / (4 + (e * e).sum(-1))
            mu = (v[:, :, None] * near).sum(1) / np.maximum(1e-10, v.sum(1)[:, None])
        add(name, np.concatenate([ref[:, :k], mu[:, None, :]], axis=1), pi)
    return count, output


def score_model(flow, v, pi):
    # Proper marginal log score. The observed target is never used to pick a mode.
    prob = 0.95 * (pi * density(flow[:, None, :] - v)).sum(1) + 0.05 * density(
        flow, 12.0
    )
    hard = v[np.arange(len(v)), pi.argmax(1)]
    return -np.log(prob), np.linalg.norm(hard - flow, axis=1)
