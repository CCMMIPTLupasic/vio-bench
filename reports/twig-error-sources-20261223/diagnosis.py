"""Cross-check on LiDAR and reference poses. These measurements never enter estimate()."""

from evaluate import *


def compare():
    z = batch(load("straight"), 3)
    estimates = {k: estimate(z, *opt, False) for k, opt in OPTIONS.items()}
    truth = lidar(z)
    valid = np.isfinite(truth) & (estimates["both"]["depth"] > 0.2)
    result = []
    points = []
    for plain in [False, True]:
        q, t = reftruth(load("straight_eval"), z, 3, plain)
        target = project(q, t, truth, z["K"], z["fb"])[0]
        xy_error = norm(z["y"] - target)
        depth_error = abs(truth / z["d"] - 1)
        if not plain:
            for i in np.flatnonzero(valid):
                points.append(
                    dict(
                        id=z["ids"][i],
                        frame=z["b"][i],
                        main=z["main"][i],
                        depth_err=depth_error[i],
                        track_err=xy_error[i],
                        **{
                            label + "_" + c: v[c][i]
                            for label, v in estimates.items()
                            for c in ("pD", "pT")
                        },
                    )
                )
        for limT in (1.5, 2.0, 3.0):
            for limD in (0.075, 0.10, 0.15):
                badT = xy_error > limT
                badD = depth_error > limD
                sel = valid & (badT != badD)
                for label, v in estimates.items():
                    score = v["pD"] - v["pT"]
                    result.append(
                        dict(
                            plain=plain,
                            limT=limT,
                            limD=limD,
                            method=label,
                            N=valid.sum(),
                            frames=len(np.unique(z["b"][sel])),
                            clean=(valid & ~badD & ~badT).sum(),
                            both=(valid & badD & badT).sum(),
                            onlyD=(sel & badD).sum(),
                            onlyT=(sel & badT).sum(),
                            hitD=(sel & badD & (score > 0)).sum(),
                            hitT=(sel & badT & (score < 0)).sum(),
                            auc=auc(score[sel], badD[sel]),
                        )
                    )
    save("diagnosis", result)
    save("lidar_points", points)


def predict_future(n):
    z = batch(load(n), 3)
    gt = load(n + "_eval")
    y = gt["future"][z["ids"], 1]
    obs = estimate(z)
    ix = (obs["depth"] > 0.2) & np.isfinite(y[:, 0])
    q, t = reftruth(gt, dict(z, b=np.where(ix, z["b"], 0)), 5)
    err = line_error(z, q, t, y)
    direction = obs["J"] / np.maximum(norm(obs["J"])[:, None], 1.0e-10)
    perp = norm(obs["e"] - direction * np.sum(obs["e"] * direction, axis=1)[:, None])
    metrics = {"norm": norm(obs["e"]), "perp": perp, "neighbor": obs["share"]}
    for label, opt in OPTIONS.items():
        v = estimate(z, *opt, False)
        metrics[label] = v["pT"]
    return [
        dict(
            clip=n,
            method=key,
            n=ix.sum(),
            bad=sum(err[ix] > 2),
            auc=auc(val[ix], err[ix] > 2),
        )
        for key, val in metrics.items()
    ]


if __name__ == "__main__":
    compare()
    save("forecast", sum([predict_future(n) for n in CLIPS], []))
