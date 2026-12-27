"""Offline diagnostic on repeated KLT observations with lidar withheld from the estimator."""

import numpy as np
from repeat import estimate, geometry, integrate, Rotation, NAMES, region_id
from experiment import save
from cache import ROUTES


def one(n):
    z = np.load("inputs/" + n + ".npz")
    p = z["points"]
    fb = float(z["fxB"])
    R = integrate(z["time"], z["stamps"], z["rates"]) * Rotation.from_matrix(
        z["T"][:3, :3]
    )
    o = z["obs"]
    dt = np.load("samples/" + n + ".npz")["d"]
    ix = o[:, 0].astype(int)
    ok = (p[ix, 3] > 0) & (dt > 0)
    ix = ix[ok]
    dt = dt[ok]
    s = p[ix, 0].astype(int)
    t = o[ok, 1].astype(int)
    uv = np.c_[p[ix, 1:3], o[ok, 2:4]]
    ds = p[ix, 3] * fb
    a, good = geometry(s, t, uv, z["K"], R)
    # Freeze all inputs prior to reading the evaluation patches.
    pred = {}
    count = {}
    for age in [2, 8]:
        sel = good & (t - s <= age)
        count[age] = np.bincount(ix[sel], minlength=len(p))
        out = estimate(s, t, uv, ix, ds, dt, a, sel)
        pred[age] = np.zeros((len(p), len(NAMES)))
        pred[age][ix] = out
    # Match the exact same track set at both horizons below.
    stats = []
    rng = np.random.default_rng(112)
    for typ in ["common", "field"]:
        if typ == "common":
            u, v = np.ones(len(s)), np.ones(len(t))
        else:
            field = rng.choice([-1.0, 1.0], size=100000)
            u = field[region_id(s, uv[:, :2])]
            v = field[region_id(t, uv[:, 2:])]
        for age in [2, 8]:
            sel = good & (t - s <= age)
            a1, a2 = [
                estimate(s, t, uv, ix, ds + sign * u, dt + sign * v, a, sel)
                for sign in (-0.5, 0.5)
            ]
            _, first = np.unique(ix[sel], return_index=True)
            index = np.flatnonzero(sel)[first]
            recovery = ((a1 - a2) * u[:, None])[index].mean(0)
            stats.append(
                dict(
                    route=n,
                    age=age,
                    kind=typ,
                    n=len(first),
                    median_leverage=np.median(abs(1 - a[sel])),
                    **dict(zip(NAMES, recovery)),
                )
            )
    lidar = np.load("inputs/" + n + "_lidar.npz")
    D = lidar["patch"].astype(float)
    stable = ((D > 0).sum(1) >= 5) & (
        D.max(1) < 1.1 * np.where(D > 0, D, np.inf).min(1)
    )
    truth = np.zeros(len(p))
    truth[lidar["ids"][stable]] = np.nanmedian(
        np.where(D[stable] > 0, D[stable], np.nan), axis=1
    )
    valid = (truth > 0.025) & (truth < 1) & (p[:, 3] > 0)
    out = []
    for group, mask in [
        ("available", count[8] > 0),
        ("repeated", (count[2] > 0) & (count[8] >= 2)),
        ("all", np.ones(len(p), bool)),
    ]:
        use = valid & mask
        if not use.any():
            continue
        d = p[use, 3] * fb
        ref = truth[use] * fb
        for age in (2, 8):
            for j, name in enumerate(["base"] + NAMES):
                dx = pred[age][use, j - 1] if j else np.zeros(len(d))
                test = np.where(d + dx > 0.5, d + dx, d)
                err = abs(ref / test - 1)
                out.append(
                    dict(
                        route=n,
                        age=age,
                        subset=group,
                        method=name,
                        n=len(d),
                        bias=np.median(test - ref),
                        mad_px=np.median(abs(test - ref)),
                        median=100 * np.median(err),
                        mean=100 * err.mean(),
                        p90=100 * np.percentile(err, 90),
                        wins=np.mean(err < abs(ref / d - 1)),
                    )
                )
    return out, stats


if __name__ == "__main__":
    data = [one(n.removeprefix("klt-")) for n in ROUTES[:6]]
    save("lidar", sum([r for r, s in data], []))
    save("injected", sum([s for r, s in data], []))
