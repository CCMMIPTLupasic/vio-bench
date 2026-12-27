"""Diagnostic only. Reference poses set all variables except a scalar translation multiplier."""

import numpy as np
from collect import ROUTES
from experiment import save
from pathlib import Path


def one(n):
    x = np.load("labels/" + n + ".npy")
    # One forward direction per adjacent pair to avoid duplicate reverse measurements.
    x = x[(x[:, 11] + 1 == x[:, 12]) & (x[:, 10] > 1)]
    idx = 2 * x[:, 9] + x[:, 11]
    ys = []
    rng = np.random.default_rng(42)
    for k in np.unique(idx):
        z = x[idx == k]
        if len(z) < 12:
            continue
        d = -z[:, 0] / z[:, 10]
        # Solving r + d*A = 0 along A. Use nonoverlapping spatial halves.
        order = z[:, 13].argsort()
        a, b = np.array_split(order, 2)
        ys.append([k, len(z), np.median(d), np.median(d[a]), np.median(d[b])])
    y = np.array(ys)
    if len(y) < 5:
        return []
    save(
        "ct/" + n + "-split",
        [dict(pair=k, count=m, full=d, left=a, right=b) for k, m, d, a, b in y],
    )
    a, b = y[:, 3:].T
    null = [np.corrcoef(a, rng.permutation(b))[0, 1] for _ in range(500)]
    return [
        dict(
            route=n,
            pairs=len(y),
            corr=np.corrcoef(a, b)[0, 1],
            shuffle95=np.percentile(null, 95),
            same_sign=np.mean(a * b > 0),
            median=np.median(y[:, 2]),
            mad=np.median(abs(y[:, 2] - np.median(y[:, 2]))),
        )
    ]


if __name__ == "__main__":
    save("shared", sum(map(one, ROUTES), []))
