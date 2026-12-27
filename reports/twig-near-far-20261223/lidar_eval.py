"""Score causal shifts on separate short clips. No lidar input to calibration."""

from depth import ROUTES
from experiment import save
import numpy as np


def check(n):
    name = n.removeprefix("klt-")
    z = np.load("lidar/" + name + ".npz")
    lidar = np.load("lidar/" + name + "_lidar.npz")
    p = z["points"]
    fb = float(z["fxB"])
    D = lidar["patch"].astype(float)
    stable = ((D > 0).sum(1) >= 5) & (
        D.max(1) < 1.1 * np.where(D > 0, D, np.inf).min(1)
    )
    truth = np.zeros(len(p))
    truth[lidar["ids"][stable]] = np.nanmedian(
        np.where(D[stable] > 0, D[stable], np.nan), axis=1
    )
    valid = (truth > 0.025) & (truth < 1) & (p[:, 3] > 0)
    d = p[valid, 3] * fb
    ref = truth[valid] * fb
    clock = z["time"][p[valid, 0].astype(int)]
    stamp = np.load("logs/" + n + "-ref.npy")[:, 0]
    k = np.searchsorted(stamp, clock + 1.0e-7, side="right") - 1
    assert min(k) >= 0 and max(clock - stamp[k]) < 0.25
    out = []
    for mode in ("raw", "fixed", "matched", "joint", "guard", "agree", "pool"):
        add = (
            np.load("logs/" + n + "-" + mode + ".npy")[k]
            if mode != "raw"
            else np.zeros(len(d))
        )
        err = abs(ref / (d + add) - 1)
        out.append(
            dict(
                route=n,
                model=mode,
                N=len(d),
                bias=np.median(d + add - ref),
                correction=np.median(add),
                median=100 * np.median(err),
                p90=100 * np.percentile(err, 90),
            )
        )
    return out


if __name__ == "__main__":
    save("lidar", sum(map(check, ROUTES[:4]), []))
