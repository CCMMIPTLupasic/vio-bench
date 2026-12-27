import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ape_metric import align, rms
from long_graph import NAMES, Graph, norm


def score(a, g, x):
    gt = a["gt"]
    ref = np.column_stack([np.interp(g.time, gt[:, 0], p) for p in gt[:, 1:4].T])
    body = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:]))(g.time)
    ref += body.apply(a["T"][:3, 3])
    p, angles, d = g.unpack(x)
    error = align(p, ref) - ref
    r = norm(ref[17:] - ref[:-17])
    s = norm(p[17:] - p[:-17])
    ok = r > 0.5
    return dict(
        ape=rms(error),
        p95=np.percentile(norm(error), 95),
        scale2=np.sqrt(np.mean((s[ok] / r[ok] - 1) ** 2)) * 100,
        signed2=100 * (sum(s[ok]) / sum(r[ok]) - 1),
        rpe=rms(error[17:] - error[:-17]),
    )


def load(n):
    a = dict(np.load("inputs/" + n + ".npz"))
    a["stereo"] = dict(np.load("inputs/" + n + "_stereo.npz"))
    return a


def task(n):
    a = load(n)
    g = Graph(a)
    results = []
    for mode in ["base", "early_stereo"]:
        x, r = g.solve(mode, 96)
        assert r["valid"] == sum(g.use)
        for limit in [2, 8, 24, 96]:
            z = g.checkpoints.get(limit, x)
            results.append(
                dict(route=n, frames=mode, limit=limit, **score(a, g, z), **r)
            )
        print(n, mode, round(results[-1]["ape"], 6), r["iters"], r["alpha"], flush=True)
        np.savez_compressed(
            f"paths/{n}_{mode}",
            **{str(k): a for k, a in g.checkpoints.items()},
            final=x,
        )
    return results


if __name__ == "__main__":
    from pathlib import Path

    Path("paths").mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(task, ["pathA", "pathB", *NAMES]), [])
    with open("production.csv", "w") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)
