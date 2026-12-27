"""Cross-fit conditional error distributions. Group the two Ponds drives."""

import numpy as np
from scipy.special import ndtr
from tools.native_joint.likelihood import bins, C, responsibility
from collect import ROUTES
from experiment import save
from pathlib import Path

CARS = ROUTES[:4]
MODES = ["gauss", "global", "scatter", "width", "prob", "centre", "local_gauss"]


def training(n):
    omit = ["klt-ponds", "klt-long"] if n in ["klt-ponds", "klt-long"] else [n]
    return [s for s in CARS if s not in omit]


def fit(e, mode, common=None):
    e2 = e * e
    var = e2.mean(0)
    if mode in ("gauss", "local_gauss"):
        return np.r_[np.sqrt(var), 0.0]
    pi = 0.05
    if mode == "prob":
        var = common[:2] ** 2
    if mode == "width":
        pi = common[2]
    for _ in range(150):
        q = e2[:, 0] / var[0] + e2[:, 1] / var[1]
        g = responsibility(q, pi)
        old = np.r_[var, pi]
        if mode != "prob":
            var = ((1 - (1 - C**-2) * g[:, None]) * e2).mean(0)
        if mode != "width":
            pi = np.clip(g.mean(), 1.0e-6, 1.0 - 1.0e-6)
        if np.max(abs(old - np.r_[var, pi])) < 1.0e-7:
            break
    return np.r_[np.sqrt(var), pi]


def table(x, mode, common):
    if mode == "global":
        return common[None]
    idx = bins(x[:, 2:8], mode)
    return np.array(
        [
            fit(x[idx == k, :2], mode, common) if (idx == k).sum() >= 60 else common
            for k in range(1 if mode == "gauss" else 17)
        ]
    )


def score(x, tab, mode):
    p = tab[bins(x[:, 2:8], mode)]
    s = p[:, :2]
    prob = p[:, 2]
    q = ((x[:, :2] / s) ** 2).sum(1)
    nll = np.log(2 * np.pi * s.prod(1)) - np.logaddexp(
        np.log1p(-prob) - q / 2,
        np.log(np.maximum(prob, 1.0e-300)) - 2 * np.log(C) - q / (2 * C**2),
    )
    if (prob == 0).all():
        nll = np.log(2 * np.pi * s.prod(1)) + q / 2
    out = dict(n=len(x), nll=nll.mean(), pi=prob.mean())
    for i, axis in enumerate(["along", "cross"]):
        truth = abs(x[:, i]) > 1
        risk = 2 * ((1 - prob) * ndtr(-1 / s[:, i]) + prob * ndtr(-1 / (C * s[:, i])))
        out.update(
            {
                axis + "_observed": truth.mean(),
                axis + "_predicted": risk.mean(),
                axis + "_brier": ((truth - risk) ** 2).mean(),
            }
        )
    return out


if __name__ == "__main__":
    Path("models").mkdir(exist_ok=True)
    stats = []
    for n in ROUTES:
        train = training(n)
        assert n not in train
        x = np.vstack([np.load("labels/" + k + ".npy") for k in train])
        common = fit(x[:, :2], "global")
        tabs = {m: table(x, m, common) for m in MODES}
        np.savez("models/" + n, train=train, **tabs)
        y = np.load("labels/" + n + ".npy")
        for mode, tab in tabs.items():
            r = score(y, tab, mode)
            stats.append(dict(route=n, model=mode, **r))
        print(n, common, flush=True)
    save("calibration", stats)
