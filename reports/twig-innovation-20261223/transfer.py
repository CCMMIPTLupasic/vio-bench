from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ape_metric import align, rms
from evaluate import save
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


def weights(a, g, q, model):
    meta = a["meta"][a["rho"] > 0]
    assert np.array_equal(meta["target"], g.j)
    key = meta["point_id"].astype(int)
    pid = key // 200 * 100 + key % 100
    lookup = np.full((4200, len(g.time)), -1)
    lookup[q["pid"], q["t"] + 2] = np.arange(len(q["pid"]))
    r = lookup[pid, g.j]
    ok = (r >= 0) & g.use
    assert np.all(np.isin(g.age[ok], [3, 5, 7, 9]))
    w = np.ones(len(r))
    if model == "base":
        return w, ok
    name = "simple" if model in ("center", "shuffle") else model
    w[ok] = 1 - q[name][r[ok]]
    if model in ("center", "shuffle"):
        rng = np.random.default_rng(413)
        group = g.i * len(g.time) + g.j
        for edge in np.unique(group[ok]):
            ix = np.flatnonzero(ok & (group == edge))
            w[ix] /= w[ix].mean()
            if model == "shuffle":
                w[ix] = rng.permutation(w[ix])
    assert np.isfinite(w).all() and (w > 0).all()
    return w, ok


def task(n):
    a = dict(np.load("graph_inputs/" + n + ".npz"))
    g = Graph(a)
    results = []
    q = dict(np.load("predictions/" + n + "_all.npz"))
    for mode in ("base", "age", "simple", "center", "shuffle", "axes", "depth"):
        g.confidence, ok = weights(a, g, q, mode)
        g.at24 = None
        x, r = g.solve("base", 96)
        assert r["valid"] == g.use.sum()
        for limit, z in [(24, g.at24 if g.at24 is not None else x), (96, x)]:
            results.append(
                dict(
                    route=n,
                    model=mode,
                    limit=limit,
                    eligible=int(ok.sum()),
                    n=int(g.use.sum()),
                    mean_weight=g.confidence[ok].mean(),
                    **score(a, g, z),
                    iters96=r["iters"],
                    alpha96=r["alpha"],
                    step96=r["last_step"],
                )
            )
        print(n, mode, round(results[-1]["ape"], 6), r["iters"], r["alpha"], flush=True)
    return results


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        save("transfer", sum(pool.map(task, NAMES), []))
