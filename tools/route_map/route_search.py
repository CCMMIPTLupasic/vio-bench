"""Coarse cross-season search with a forward-moving route prior and a causal query history."""

import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.distance import cdist


def descriptor(im):
    small = cv2.resize(im, (320, 200), interpolation=cv2.INTER_AREA).astype("f")
    a = cv2.GaussianBlur(small, (5, 5), 1)
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(a, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx)
    f = np.stack(
        [
            cv2.resize(
                mag * np.maximum(0, np.cos(2 * (ang - w))) ** 3,
                (20, 12),
                interpolation=cv2.INTER_AREA,
            )
            for w in np.arange(6) * np.pi / 6
        ],
        axis=2,
    )
    return np.sqrt(f)[:4].ravel()


def load(n):
    tr = np.loadtxt(n + "_balancedpace.txt")
    ids = np.load(n + ".npz")["ids"]
    st = tr[ids, 0]
    x = tr[ids, 1:4]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    with ZipFile(n + "_images.zip") as a:
        f = np.stack(
            [
                descriptor(cv2.imdecode(np.frombuffer(a.read(str(i) + ".jpg"), "B"), 0))
                for i in ids
            ]
        )
    return s, f, st


def search(s, v, a, b, horizon=24.0, k=20):
    """s, v: distance in reference and query. a, b: corresponding descriptor arrays."""
    if (
        len(s) != len(a)
        or len(v) != len(b)
        or np.any(np.diff(s) < 0)
        or np.any(np.diff(v) < 0)
    ):
        raise ValueError("Monotone distances required")
    mu = a.mean(0)
    mean = (k * mu + b.cumsum(0)) / (np.arange(len(b)) + 1 + k)[:, None]
    cost = np.nan_to_num(cdist(b - mean, a - mu, "cosine"), nan=1.0)
    acc = cost.copy()
    ct = np.ones_like(cost)
    for step in np.arange(0.8, horizon, 0.8):
        i = np.searchsorted(v, v - step)
        j = np.searchsorted(s, s - step)
        take = (v[:, None] >= step) & (s[None, :] >= step)
        acc += cost[i[:, None], j[None, :]] * take
        ct += take
    return cost, acc / ct


def gtxy(n, t):
    g = np.load(n + "_cam.npz")["gt"]
    return np.array([np.interp(t, g[:, 0], h) for h in g[:, 1:3].T]).T


def evaluate(s, v, a, b, D, start):
    v = v[start:] - v[start]
    c, z = search(s, v, a, b[start:])
    results = {}
    for mode, cost in [
        ("distance", abs(s[None, :] - v[:, None])),
        ("single", c),
        ("history", z),
    ]:
        e = D[start:][np.arange(len(v)), cost.argmin(1)]
        results[mode] = dict(
            n=len(e),
            within5=int(sum(e < 5)),
            median=float(np.median(e)),
            p95=float(np.percentile(e, 95)),
            max=float(e.max()),
        )
    return results


if __name__ == "__main__":
    cv2.setNumThreads(1)
    s, a, t = load("summer")
    v, b, u = load("winter")
    single, history = search(s, v, a, b)
    D = cdist(gtxy("winter", u), gtxy("summer", t))
    np.savez(
        "search.npz", s=s, v=v, a=a, b=b, t=t, u=u, single=single, history=history, D=D
    )
    data = {i: evaluate(s, v, a, b, D, i) for i in (0, 20, 40, 60, 80, 100)}
    print(data[0])
    Path("search.json").write_text(json.dumps(data, indent=2))
