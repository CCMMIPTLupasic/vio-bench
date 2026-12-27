from pipeline import NAMES, save
from experiment import data
from metric import metrics
from proposals import norm
import numpy as np


def compare(n):
    a, _, _, _ = data(n)
    v = dict(np.load("cache/" + n + "_results.npz"))
    gt = np.load("inputs/" + n + "_truth.npy")
    d = norm(np.diff(gt, axis=0))
    errs = {k: abs(norm(x) * a["dt"] - d) * 1000 for k, x in v.items()}
    rows = []
    for k, x in v.items():
        err = errs[k]
        j = np.isfinite(err)
        rows.append(
            dict(
                scene=n,
                method=k,
                **metrics(a, gt, x),
                p95_mm=np.percentile(err[j], 95),
                median_mm=np.median(err[j]),
                win_vs_points=np.mean(err[j] < errs["points"][j]),
            )
        )
    steps = [
        dict(scene=n, i=i, **{k: y[i] for k, y in errs.items()})
        for i in np.flatnonzero(np.isfinite(errs["h0"]))
    ]
    return rows, steps


if __name__ == "__main__":
    tables = [compare(n) for n in NAMES]
    for name, rows in zip(["summary", "steps"], zip(*tables)):
        save(name, sum(rows, []))
