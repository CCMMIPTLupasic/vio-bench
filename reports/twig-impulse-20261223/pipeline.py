"""Camera motion plausibility conditional on previous short-track velocities."""

from check import load, pair
from mixture import fit, norm, prediction
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np


NAMES = ["winter", "summer", "m3ed"]


def fb(n):
    return 63.45581448 if n == "m3ed" else 29.449032


def save(name, rows):
    with open(name + ".csv", "w") as out:
        w = csv.DictWriter(out, rows[0])
        w.writeheader()
        w.writerows(rows)


def prior(a, baseline, i):
    # Transport previous increments into the current camera frame before taking a median.
    H = np.eye(3)
    past = []
    for j in range(i - 1, max(-1, i - 7), -1):
        H = H @ a["R"][j + 1]
        if np.isfinite(baseline[j]).all():
            past.append(H @ baseline[j] / a["dt"][j])
    if len(past) < 4:
        return None
    return np.median(past, axis=0) * a["dt"][i]


def decide(a, i, n, o, history, seed=17, short=None, already=None, keep=False):
    R = a["R"][i]
    L = a["lever"]
    K = a["K"]
    g = fit(o, K, R, fb(n), seed, keep_supported=keep) if already is None else already
    if g is None:
        return None, None
    x = g.t + R @ L - L
    val = np.array([np.sum((~g.train) & (g.label == k)) for k in range(len(x))])
    enough = (g.support >= 12) & (val >= 5) & (g.spread >= 3)
    # If separate KLT observations exist, score each CT3 hypothesis on all of them.
    if short is not None and len(short):
        errors = prediction(short, K, R, fb(n), g.t)
        cross = np.mean(errors < 3.0, axis=0)
        short_vote = np.mean(np.log1p(errors**2 / 4), axis=0).argmin()
        enough &= ((errors < 3.0).sum(0) >= 10) & (cross >= 0.2)
    else:
        cross = np.zeros(len(x))
        short_vote = g.support.argmax()
    distance = norm(x - history) if history is not None else np.full(len(x), np.inf)
    gate = max(0.04, 0.35 * norm(history)) if history is not None else 0
    accept = np.flatnonzero(enough & (distance <= gate))
    chosen = int(accept[0]) if len(accept) == 1 else -1
    why = (
        "ok"
        if chosen >= 0
        else (
            "ambiguous"
            if len(accept) > 1
            else "weak"
            if not enough.any()
            else "no_history"
            if history is None
            else "conflict"
        )
    )
    record = dict(
        one=norm(g.single + R @ L - L),
        N=len(o),
        groups=len(x),
        gain=g.gain,
        step0=norm(x[0]),
        step1=norm(x[1]) if len(x) > 1 else np.nan,
        support0=g.support[0],
        support1=g.support[1] if len(x) > 1 else 0,
        check0=val[0],
        check1=val[1] if len(x) > 1 else 0,
        cells0=g.spread[0],
        cells1=g.spread[1] if len(x) > 1 else 0,
        klt0=cross[0],
        klt1=cross[1] if len(x) > 1 else np.nan,
        hist=norm(history) if history is not None else np.nan,
        gate=gate,
        majority=norm(x[g.support.argmax()]),
        short=norm(x[short_vote]),
        closest=norm(x[distance.argmin()]),
        choice=chosen,
        status=why,
        estimate=norm(x[chosen]) if chosen >= 0 else np.nan,
    )
    return g, record
