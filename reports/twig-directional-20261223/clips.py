from long_graph import *
from concurrent.futures import ProcessPoolExecutor


def score(a, g, x):
    gt = a["gt"]
    ref = np.column_stack([np.interp(g.time, gt[:, 0], p) for p in gt[:, 1:4].T])
    body = __import__("scipy").spatial.transform.Slerp(
        gt[:, 0], Rotation.from_quat(gt[:, 4:])
    )(g.time)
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


def task(item):
    n, gate, steps = item
    a = dict(np.load("inputs/" + n + ".npz"))
    g = Graph(a, gate=gate)
    rows = []
    for mode in MODES:
        x, r = g.solve(mode, steps)
        stats = score(a, g, x)
        print(
            n,
            mode,
            round(stats["ape"], 4),
            r["iters"],
            round(r["last_step"], 4),
            r["alpha"],
            flush=True,
        )
        assert r["valid"] == sum(g.use)
        rows.append(
            dict(
                route=n, mode=mode, gate=gate, steps=steps, total=len(g.i), **stats, **r
            )
        )
        np.save(f"paths/{n}_{gate}_{steps}_{mode}", x)
        save(f"paths/{n}_{gate}_{steps}", rows)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        save("clips", sum(pool.map(task, [(n, 100, 24) for n in NAMES]), []))
