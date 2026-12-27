"""Replay a selector with or without feedback from rejected visual inputs."""

import numpy as np
from impulse import Forecast, choose, norm
from pipeline import NAMES, save


def simulate(
    f,
    k,
    b,
    end,
    policy,
    hidden=0,
    limit=1.5,
    grace=3.0,
    missing=False,
    legacy=False,
    drifting=False,
):
    # f is shared. Only replace history inside this trial, then restore.
    mode, feedback = policy.split("_")
    saved = f.V[b:end].copy()
    result = []
    h = None
    streak = 0
    trend = None
    for i in range(b, end):
        fresh = f.anchor(i)
        if fresh is not None and fresh[1] is not None and fresh[0][-1] == i - 1:
            h = fresh
            if drifting:
                trend = f.trend(i) if drifting == 1 else f.consistent(i)
        elif not legacy and h is not None and f.valid[i - 1]:
            h = (np.r_[h[0], i - 1][-6:], h[1])
        eligible = k["eligible"][i].copy()
        speed = norm(k["x"][i]) / f.dt[i]
        if i < b + hidden:
            eligible &= False if missing else speed <= 0.35
        age = np.nan if h is None else f.t[i + 1] - f.t[h[0][-1] + 1]
        pred = np.full(3, np.nan)
        if h is not None and age <= (limit if legacy else grace):
            pred = f.predict(i, i, h, trend)[int(mode == "imu")]
        pick = choose(k["x"][i], eligible, pred)
        if age > limit:
            streak = streak + 1 if pick >= 0 else 0
            if streak < 3:
                pick = -1
        else:
            streak = 0
        chosen = k["x"][i, pick] if pick >= 0 else np.full(3, np.nan)
        result.append(
            dict(
                policy=policy,
                b=b,
                i=i,
                hidden=int(i < b + hidden),
                age=age,
                pred=norm(pred) / f.dt[i],
                step=norm(chosen),
                pick=pick,
            )
        )
        if feedback == "safe":
            f.V[i] = -f.C[i + 1] @ chosen / f.dt[i]
        elif i < b + hidden:
            j = np.flatnonzero(eligible)
            assert len(j) == 1
            f.V[i] = -f.C[i + 1] @ k["x"][i, j[0]] / f.dt[i]
        f.valid[i] = np.isfinite(f.V[i, 0])
    f.V[b:end] = saved
    f.valid[b:end] = np.isfinite(saved[:, 0])
    return result


def metrics(n, rows, gt, k, segment):
    y = np.array([gt[r["i"]] for r in rows])
    out = np.array([r["step"] for r in rows])
    p = np.array([r["pred"] for r in rows])
    use = np.isfinite(y) & np.isfinite([k["winner"][r["i"], 0] for r in rows])
    e = abs(out - y)
    gate = np.maximum(0.05, 0.3 * y)
    return dict(
        route=n,
        policy=rows[0]["policy"],
        segment=segment,
        N=use.sum(),
        predicted=(use & np.isfinite(p)).sum(),
        accepted=(use & np.isfinite(out)).sum(),
        wrong=(use & (e > gate)).sum(),
        strict=(use & (e > gate / 2)).sum(),
        mae_mm=1000 * np.mean(e[use & np.isfinite(out)])
        if (use & np.isfinite(out)).any()
        else np.nan,
    )


def run(legacy=False):
    summaries = []
    logs = []
    trials = []
    for n in NAMES:
        z = dict(np.load("inputs/" + n + "_imu.npz"))
        k = dict(np.load("bank/" + n + ".npz"))
        f = Forecast(z, k["winner"])
        gt = np.load("inputs/" + n + "_truth.npy")
        speed = norm(k["x"]) / f.dt[:, None]
        conflict = ((speed <= 0.35) & k["eligible"]).any(1) & (
            (speed >= 1) & k["eligible"]
        ).any(1)
        ids = np.where(conflict)[0]
        starts = [
            b
            for run in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1)
            if len(run) >= 10
            for b in run[::10]
            if b + 10 <= run[-1] + 1 and b + 15 <= len(speed)
        ]
        start = next(
            i
            for i in range(len(speed))
            if (a := f.anchor(i)) is not None and a[1] is not None and a[0][-1] == i - 1
        )
        for policy in ["cv_raw", "imu_raw", "cv_safe", "imu_safe"]:
            full = simulate(f, k, start, len(speed), policy, legacy=legacy)
            summaries.append(metrics(n, full, gt, k, "full"))
            logs.extend([dict(route=n, **r, truth=gt[r["i"]]) for r in full])
            if starts:
                stress = sum(
                    [
                        simulate(f, k, b, b + 15, policy, 10, legacy=legacy)
                        for b in starts
                    ],
                    [],
                )
                trials.extend([dict(route=n, **r, truth=gt[r["i"]]) for r in stress])
                for s, use in [
                    ("hidden", [r for r in stress if r["hidden"]]),
                    ("return", [r for r in stress if r["i"] == r["b"] + 10]),
                    ("next5", [r for r in stress if not r["hidden"]]),
                ]:
                    summaries.append(metrics(n, use, gt, k, s))
    if legacy:
        save("original_memory", summaries)
        return
    save("replay", logs)
    save("stress", trials)
    save("memory", summaries)


if __name__ == "__main__":
    run(True)
    run()
