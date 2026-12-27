from memory import run, baseline
from pipeline import NAMES, save
from metric import metrics
import numpy as np


def load_modes(n):
    return dict(np.load("cache/" + n + "_modes.npz"))


def variants(a):
    for k in ["base", "visual"]:
        yield k, baseline(a, k)
    for beta in [1.0, 0.5, 0.25, 0.125]:
        for tag, kw in [
            ("one", dict(greedy=True)),
            ("multi", {}),
            ("lag1", dict(lag=1)),
            ("lag3", dict(lag=3)),
            ("lag8", dict(lag=8)),
        ]:
            r = run(a, beta=beta, **kw)
            for pick in ["map", "mean"]:
                yield f"{tag}_{beta:g}_{pick}", r[pick]


if __name__ == "__main__":
    rows = []
    for n in NAMES:
        a = load_modes(n)
        estimates = dict(variants(a))
        gt = np.load("inputs/" + n + "_truth.npy")
        for k, v in estimates.items():
            rows.append(dict(scene=n, method=k, **metrics(a, gt, v)))
    save("metrics", rows)
