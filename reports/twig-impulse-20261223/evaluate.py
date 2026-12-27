from pipeline import NAMES, load, pair, decide, prior, fb, save
from impulse import Forecast, choose, norm
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor

MODES = ["cv", "imu", "hold", "reverse"]
DEPTHS = [1, 3, 6, 10, 20, 30]


def record(n, b, i, f, k, h):
    x = k["x"][i]
    el = k["eligible"][i]
    row = dict(
        route=n,
        b=b,
        i=i,
        span=i - b + 1,
        seconds=f.t[i + 1] - f.t[b],
        dt=f.dt[i],
        majority=norm(k["winner"][i]),
        s0=norm(x[0]),
        s1=norm(x[1]),
        eligible0=int(el[0]),
        eligible1=int(el[1]),
    )
    for m, p in zip(MODES, h):
        pick = choose(x, el, p)
        row[m] = norm(p) / f.dt[i]
        row[m + "_pick"] = pick
        row[m + "_step"] = norm(x[pick]) if pick >= 0 else np.nan
    return row


def run(n):
    a = load(n)
    z = dict(np.load("inputs/" + n + "_imu.npz"))
    k = dict(np.load("bank/" + n + ".npz"))
    w = k["winner"]
    f = Forecast(z, w)
    np.testing.assert_allclose(
        (f.C[1:].transpose(0, 2, 1) @ f.C[:-1])[int(z["start"]) :],
        a["R"][int(z["start"]) :],
        atol=1.0e-10,
    )
    out = []
    cases = []
    for b in range(len(w)):
        anchor = f.anchor(b)
        for d in DEPTHS:
            i = b + d - 1
            if i >= len(w):
                break
            h = f.predict(b, i, anchor)
            if d == 1 and (old := prior(a, w, i)) is not None:
                np.testing.assert_allclose(h[0], old, atol=1.0e-10)
            out.append(record(n, b, i, f, k, h))
    for path in sorted(Path("inputs").glob(n + "_???_??.npz")):
        packet, k0 = map(int, path.stem.split("_")[1:])
        c = np.load(path)
        i = int(c["i"])
        for label, b in [("live", i), ("frozen", packet - 12)]:
            h = f.predict(b, i, f.anchor(b))
            row = dict(route=n, packet=packet, k=k0, i=i, history=label, dt=f.dt[i])
            g = None
            for m, p in zip(MODES[:2], h):
                g, r = decide(
                    a, i, n, c["ct"], p, short=pair(a, i), already=g, keep=True
                )
                x = g.t + a["R"][i] @ a["lever"] - a["lever"]
                row[m] = norm(p) / f.dt[i]
                row[m + "_step"] = r["estimate"]
                row[m + "_status"] = r["status"]
                for j in [0, 1]:
                    row["s" + str(j)] = r["step" + str(j)]
                    row[m + "_res" + str(j)] = (
                        norm(x[j] - p) / f.dt[i] if j < len(x) else np.nan
                    )
            cases.append(row)
    # Evaluation only.
    gt = np.load("inputs/" + n + "_truth.npy")
    for r in out + cases:
        r["truth"] = gt[r["i"]]
    return out, cases


def col(rows, k):
    return np.array([r[k] for r in rows])


def stats(raw, n):
    results = []
    metrics = []
    for d in DEPTHS:
        rows = [r for r in raw if r["span"] == d and np.isfinite(r["truth"] + r["imu"])]
        y = col(rows, "truth")
        dt = col(rows, "dt")
        pred = np.stack([col(rows, m) for m in MODES], axis=1)
        err = abs(pred - y[:, None] / dt[:, None])
        v = col(rows, "majority")
        for j, m in enumerate(MODES):
            results.append(
                dict(
                    route=n,
                    span=d,
                    seconds=np.median(col(rows, "seconds")),
                    mode=m,
                    N=len(rows),
                    mae=err[:, j].mean(),
                    med=np.median(err[:, j]),
                    p95=np.percentile(err[:, j], 95),
                    bad05=sum(err[:, j] > 0.5),
                    zero_allowed=sum((y / dt > 1) & (pred[:, j] * dt <= 0.04)),
                    moving=sum(y / dt > 1),
                )
            )
        # Same input, same candidate set and thresholds. Only predictor differs.
        both = np.isfinite(col(rows, "imu_step") + col(rows, "cv_step"))
        for m in MODES[:3]:
            step = col(rows, m + "_step")
            ok = np.isfinite(step)
            e = abs(step - y)
            lim = np.maximum(0.05, 0.3 * y)
            good = (abs(col(rows, "s0") - y) <= lim) | (abs(col(rows, "s1") - y) <= lim)
            metrics.append(
                dict(
                    route=n,
                    span=d,
                    mode=m,
                    N=np.isfinite(v).sum(),
                    accepted=sum(ok),
                    wrong=sum(e > lim),
                    wrong_strict=sum(e > lim / 2),
                    false_reject=sum(good & ~ok),
                    no_valid=sum(~good & np.isfinite(v)),
                    mae_mm=1000 * np.nanmean(e),
                    both=sum(both),
                    both_mm=1000 * np.nanmean(e[both]),
                    majority_both_mm=1000 * np.mean(abs(v[both] - y[both])),
                )
            )
    return results, metrics


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        data = list(pool.map(run, NAMES))
    save("steps", sum([x for x, c in data], []))
    save("ct", sum([c for x, c in data], []))
    tables = [stats(x, n) for n, (x, c) in zip(NAMES, data)]
    save("forecast", sum([x for x, c in tables], []))
    save("gate", sum([c for x, c in tables], []))
