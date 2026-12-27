from evaluate import *
from anchor import forecast
from proposals import norm


def analyze(n):
    a = load_modes(n)
    h = a["h0"] = forecast(a)
    est = {"base": baseline(a, "base"), "visual": baseline(a, "visual"), "forecast": h}
    for tag, kw in [
        ("one", dict(greedy=True)),
        ("multi", {}),
        ("one_lag", dict(greedy=True, lag=1)),
        ("lag1", dict(lag=1)),
        ("lag3", dict(lag=3)),
        ("single_H0", dict(share=1.0)),
        ("no_anchor", dict(lag=1, share=0.0)),
        ("no_fallback", dict(lag=1, fallback=None)),
    ]:
        result = run(a, **{**dict(fallback=4.0, share=0.5), **kw})
        est[tag] = result["mean"]
        if tag == "lag1":
            weights = result["weights"]
    gt = np.load("inputs/" + n + "_truth.npy")
    dt = a["dt"]
    ref = norm(np.diff(gt, axis=0))
    K = np.isfinite(a["E"]).sum(1)
    tested = np.isfinite(ref) & np.isfinite(h[:, 0])
    valid = tested & (K > 0)
    j = np.flatnonzero(valid)
    p = weights[j, K[j]]
    pred = {key: norm(v) * dt for key, v in est.items()}
    allsteps = np.c_[norm(a["v"]) * dt[:, None], pred["forecast"]]
    floor = np.maximum(0, ref[j] - np.nanmax(allsteps[j], axis=1))
    errors = np.abs(allsteps[j] - ref[j, None])
    bad = errors[:, 0] > 0.05
    bound = dict(
        scene=n,
        n=len(j),
        multi=int(sum(K[j] > 1)),
        h0_over_half=int(sum(p > 0.5)),
        short_all=int(sum(floor > 0)),
        mae_floor_mm=floor.mean() * 1000,
        visual_bad=int(sum(bad)),
        recovered_visual=int(sum(bad & (np.nanmin(errors[:, :3], axis=1) <= 0.05))),
        recovered_h0=int(sum(bad & (errors[:, 3] <= 0.05))),
        median_lag_ms=np.median(dt[1:]) * 1000,
    )
    steps = [
        dict(
            scene=n,
            i=i,
            dt=dt[i],
            reference=ref[i],
            K=K[i],
            h0_weight=weights[i, K[i]] if K[i] else np.nan,
            **{key: x[i] for key, x in pred.items()},
        )
        for i in np.flatnonzero(tested)
    ]
    summary = [dict(scene=n, method=key, **metrics(a, gt, v)) for key, v in est.items()]
    intervals = []
    selections = {
        "winter": [
            ("shadow", np.r_[757:768:2, 793:804:2]),
            ("brake", np.arange(934, 966)),
        ],
        "summer": [("conflict", np.arange(298, 334))],
        "m3ed": [("gap", np.arange(295, 307))],
    }
    for label, idx in selections[n]:
        intervals.append(
            dict(
                scene=n,
                region=label,
                n=len(idx),
                **{k: 1000 * np.mean(abs(y[idx] - ref[idx])) for k, y in pred.items()},
            )
        )
    return [bound], steps, summary, intervals


if __name__ == "__main__":
    for name, rows in zip(
        ["bounds", "steps", "summary", "intervals"], zip(*(analyze(n) for n in NAMES))
    ):
        save(name, sum(rows, []))
