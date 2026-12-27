"""Finite-state approximation of the continuous regional likelihood."""

import numpy as np
from proposals import norm
from anchor import forecast


def normal(logw, axis=0):
    w = np.exp(logw - logw.max(axis=axis, keepdims=True))
    return w / w.sum(axis=axis, keepdims=True)


def step(v, w, delta, candidates, loss, sigma, h0=None, share=0.0):
    pred = v + delta
    if not len(candidates):
        return pred, w, np.eye(len(w))
    # Rows correspond to parents. B[:,k] is the parent distribution given child k.
    penalty = 3.5 * np.log1p(
        (norm(pred[:, None] - candidates[None]) / (2 * sigma)) ** 2
    )
    if share:
        prior = 3.5 * np.log1p((norm(h0 - candidates) / (2 * sigma)) ** 2)
        penalty = (1 - share) * penalty + share * prior[None]
    L = np.log(np.maximum(w[:, None], 1.0e-300)) - penalty - loss[None]
    return candidates, normal(L, None).sum(0), normal(L)


def run(a, beta=1.0, sigma=0.25, greedy=False, lag=0, share=0.0, fallback=None):
    h0 = a["h0"] if "h0" in a else forecast(a)
    N = len(a["dt"])
    first = np.flatnonzero(np.isfinite(a["dv"][:, 0]))[0]
    v = a["base"][first - 1 : first]
    assert np.isfinite(v).all()
    w = np.ones(1)
    hist = []
    missed = 0
    revised = []
    for i in range(first, N):
        ok = np.isfinite(a["E"][i])
        u = a["v"][i, ok]
        loss = beta * a["E"][i, ok]
        if fallback is not None and len(u):
            u = np.vstack((u, h0[i]))
            loss = np.r_[loss, fallback]
        scale = sigma * np.sqrt(1 + missed)
        v, w, B = step(v, w, a["dv"][i], u, loss, scale, h0[i], share)
        missed = 0 if ok.any() else missed + 1
        if greedy and lag == 1 and hist:
            # One selected parent per step. Revisit only its last decision
            # with all children of the next step, using the same potentials.
            last, prob, _ = hist[-1]
            _, joint, back = step(last, prob, a["dv"][i], u, loss, scale, h0[i], share)
            revised.append(back @ joint)
        hist.append((v, w, B))
        if greedy:
            assert lag in (0, 1)
            w = np.eye(len(w))[w.argmax()]
    out = {k: np.full((N, 3), np.nan) for k in ["map", "mean"]}
    out["weights"] = np.full((N, 4), np.nan)
    for j, (v, _, _) in enumerate(hist):
        end = min(j + lag, len(hist) - 1)
        w = hist[end][1]
        for q in range(end, j, -1):
            w = hist[q][2] @ w
        if j < len(revised):
            w = revised[j]
        i = first + j
        out["weights"][i, : len(w)] = w
        out["map"][i] = v[w.argmax()]
        out["mean"][i] = w @ v
    return out


def baseline(a, source):
    out = a["base"].copy() if source == "base" else a["v"][:, 0].copy()
    for i in range(1, len(out)):
        if not np.isfinite(out[i, 0]):
            out[i] = out[i - 1] + a["dv"][i]
    return out
