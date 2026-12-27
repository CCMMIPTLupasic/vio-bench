"""Estimate two variance shares in each axis by profiled Gaussian ML."""

from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from tools.native_joint.hierarchy import cells
from tools.native_joint.likelihood import bins
from collect import ROUTES
from fit import training
from experiment import save


def sample(n, tab):
    a = np.load("labels/" + n + ".npy")
    y = a[:, :2] / tab[bins(a[:, 2:8], "centre"), :2]
    pair = a[:, 9].astype(int) + a[:, 11:13].min(1).astype(int)
    return a, y, pair, cells(a[:, 13:17])


def profile(y, pair, cell):
    tile, ix = np.unique(pair * 1024 + cell, return_inverse=True)
    j = np.unique(tile // 1024, return_inverse=True)[1]
    cnt = np.bincount(ix)
    sums = np.bincount(ix, y)
    ss = np.sum(y*y)
    n = len(y)

    def loss(v):
        # Scale independent variance to 1, profile total scale analytically.
        f, t = v
        den = 1 + t * cnt
        fp = 1 + f * np.bincount(j, cnt / den)
        h = np.bincount(j, sums / den)
        quad = ss - np.sum(t * sums**2 / den) - np.sum(f * h**2 / fp)
        return 0.5 * (np.log(quad / n) + (np.log(den).sum() + np.log(fp).sum()) / n)

    opt = minimize(
        loss, [0.15, 0.15], method="L-BFGS-B", bounds=[(0, 100)] * 2, tol=1.0e-11
    )
    assert opt.success, opt
    return opt.x / (1 + opt.x.sum())


def estimate(n):
    model = np.load("models/" + n + ".npz")
    train = training(n)
    assert train == list(model["train"]) and n not in train
    blocks = []
    for i, k in enumerate(train):
        _, y, p, c = sample(k, model["centre"])
        # Remove route intercepts for training only and bound outlier leverage.
        z = np.clip(y - np.median(y, axis=0), -3, 3)
        z -= z.mean(0)
        blocks.append(np.c_[z, p + i * 100000, c])
    x = np.vstack(blocks)
    var = np.stack(
        [profile(x[:, d], x[:, 2].astype(int), x[:, 3].astype(int)) for d in (0, 1)]
    )
    np.save("models/" + n + "-var", var)
    print(n, var.round(4).tolist(), flush=True)
    return [
        dict(route=n, axis=axis, pair=f, tile=t, individual=1 - f - t)
        for axis, (f, t) in zip(["along", "cross"], var)
    ]


if __name__ == "__main__":
    save("variance", sum(map(estimate, ROUTES), []))
