"""Measure what is independently testable, including geometry-only controls."""

from evaluate import *


def check(n, h):
    z = batch(load(n), h)
    fit = estimate(z)
    geom = estimate(z, rep=False, direct=False)
    safe = fit["depth"] > 0.2
    gt = load(n + "_eval")
    q, t = reftruth(gt, z, h)
    J = fit["J"]
    ep = J / np.maximum(1e-10, norm(J)[:, None])
    foot = fit["pred"] + ep * np.sum(ep * fit["e"], axis=1)[:, None]
    obs = dict(
        original=z["y"],
        foot=foot,
        geom=z["y"] - geom["offset"],
        both=z["y"] - fit["offset"],
        direct=np.where(np.isfinite(z["direct"]), z["direct"], z["y"]),
    )
    rows = []
    ranks = []
    truth = lidar(z) if n == "straight" else np.full(len(q), np.nan)
    target = project(q, t, truth, z["K"], z["fb"])[0]
    for label, valid, metric in [
        ("epipolar", safe, lambda y: line_error(z, q, t, y)),
        ("lidar_xy", safe & np.isfinite(truth), lambda y: norm(y - target)),
    ]:
        if not valid.any():
            continue
        for key, y in obs.items():
            e = metric(y)[valid]
            rows.append(
                dict(
                    scene=n,
                    age=h,
                    test=label,
                    N=len(e),
                    method=key,
                    median=np.median(e),
                    mean=e.mean(),
                    p90=np.percentile(e, 90),
                    over2=sum(e > 2),
                )
            )
        for key, s in dict(
            residual=norm(fit["e"]),
            perp=norm(z["y"] - foot),
            geom=geom["pT"],
            both=fit["pT"],
            neighbors=fit["share"],
        ).items():
            ranks.append(
                dict(
                    scene=n,
                    age=h,
                    test=label,
                    method=key,
                    N=valid.sum(),
                    auc=auc(s[valid], metric(z["y"])[valid] > 2),
                )
            )
    if n == "straight":
        ix = safe & np.isfinite(truth)
        for key, s in dict(
            residual=norm(fit["e"]),
            geom=geom["pD"],
            both=fit["pD"],
            change=abs(fit["delta"]) / z["d"],
            repeat=abs(np.nan_to_num(z["rep"] - z["d"])) / z["d"],
        ).items():
            ranks.append(
                dict(
                    scene=n,
                    age=h,
                    test="depth10",
                    method=key,
                    N=ix.sum(),
                    auc=auc(s[ix], abs(truth[ix] / z["d"][ix] - 1) > 0.1),
                )
            )
    return rows, ranks


if __name__ == "__main__":
    tables = [check(n, h) for n in CLIPS for h in (1, 3)]
    for label, r in zip(["independent", "ranking"], zip(*tables)):
        save(label, sum(r, []))
