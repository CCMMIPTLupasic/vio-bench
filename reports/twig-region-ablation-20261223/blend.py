"""Interpolate between spatially local and frame-wide evidence."""

import numpy as np
from pipeline import NAMES, load, pair, fb, save, ProcessPoolExecutor
from experiment import data
from factors import point_forms, Model
from soft import Evidence
from proposals import norm
from metric import metrics
from pathlib import Path


def blend_frame(o, a, n, i, C, h, proposal, sparse=False):
    dt = a["dt"][i]
    e = Evidence(
        dict(short=o, K=a["K"], R=a["R"][i], lever=a["lever"], dt=dt, fb=fb(n)),
        source="short",
    )
    h0 = -dt * C.T @ h
    starts = np.vstack((h0, proposal[np.isfinite(proposal[:, 0])], np.zeros(3)))
    Q, c = point_forms(e, h0)
    total = e.weight.sum()
    density = np.einsum("r,rn->n", e.weight, e.w) / total
    flat = np.full(len(c), 1 / len(c))
    for label, base in [("uniform", flat), ("density", density)]:
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            W = alpha * e.w + (1 - alpha) * base[None]
            if alpha == 0:
                W = base[None]
            for fixed in [False] if sparse or label == "density" else [False, True]:
                weight = e.weight if alpha else np.array([total])
                if fixed:
                    weight = weight * 20 / total
                m = Model(Q, c, weight, W)
                best, one = m.solve(starts, h0, dt, iters=12)
                yield (label, alpha, fixed, "best"), -C @ best / dt
                yield (label, alpha, fixed, "h0"), -C @ one / dt


def route(n):
    a = load(n)
    aux, h, C, props = data(n)
    est = {}
    for i in np.flatnonzero(np.isfinite(h[:, 0])):
        o = pair(a, i)
        if not len(o):
            continue
        for key, v in blend_frame(o, a, n, i, C[i + 1], h[i], props[i]):
            if key not in est:
                est[key] = h.copy()
            est[key][i] = v
    np.savez_compressed(
        "cache/" + n + "_blend",
        **{
            f"{label}_{alpha:g}": v
            for (label, alpha, fixed, init), v in est.items()
            if not fixed and init == "best"
        },
    )
    gt = np.load("inputs/" + n + "_truth.npy")
    rows = []
    for (label, alpha, fixed, init), v in est.items():
        rows.append(
            dict(
                scene=n,
                prior=label,
                alpha=alpha,
                fixed=fixed,
                init=init,
                **metrics(aux, gt, v),
            )
        )
    short = []
    for path in sorted(Path("inputs").glob(n + "_*_*.npz")):
        z = np.load(path)
        i = int(z["i"])
        pkt = int(path.stem.split("_")[1])
        shadow = n == "winter" and pkt in (769, 805)
        for tag, o in [("ct", z["ct"]), ("joint", np.vstack((pair(a, i), z["ct"])))]:
            for (label, alpha, fixed, init), v in blend_frame(
                o, a, n, i, C[i + 1], h[i], props[i], True
            ):
                err = abs(norm(v) * a["dt"][i] - norm(gt[i + 1] - gt[i])) * 1000
                short.append(
                    dict(
                        scene=n,
                        i=i,
                        shadow=shadow,
                        tracks=tag,
                        prior=label,
                        alpha=alpha,
                        init=init,
                        mm=err,
                    )
                )
    print(n, flush=True)
    return rows, short


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as p:
        tables = list(p.map(route, NAMES))
    for name, rows in zip(["blend", "blend_windows"], zip(*tables)):
        save(name, sum(rows, []))
