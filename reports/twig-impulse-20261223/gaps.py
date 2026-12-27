from memory import simulate
from impulse import Forecast, norm
from pipeline import NAMES, save
import numpy as np


def measure(n, drifting):
    z = dict(np.load("inputs/" + n + "_imu.npz"))
    k = dict(np.load("bank/" + n + ".npz"))
    f = Forecast(z, k["winner"])
    gt = np.load("inputs/" + n + "_truth.npy")
    out = []
    for b in range(20, len(f.dt), 10):
        a = f.anchor(b)
        if a is None or a[1] is None or a[0][-1] != b - 1:
            continue
        for target in [1, 2, 2.5]:
            end = f.t.searchsorted(f.t[b] + target - 0.001)
            if end + 5 > len(f.dt):
                continue
            rows = simulate(
                f, k, b, end + 5, "imu_safe", end - b, missing=True, drifting=drifting
            )
            returned = rows[-5:]
            good = [r for r in returned if np.isfinite(r["step"])]
            first = good[0]["i"] - end if good else -1
            e = [abs(r["step"] - gt[r["i"]]) for r in good]
            wrong = sum(
                delta > max(0.05, 0.3 * gt[r["i"]]) for delta, r in zip(e, good)
            )
            if not np.isfinite(gt[b : end + 5]).all():
                continue
            out.append(
                dict(
                    route=n,
                    trend=int(drifting),
                    b=b,
                    end=end,
                    target=target,
                    seconds=f.t[end] - f.t[b],
                    mae_speed=np.mean(
                        [abs(r["pred"] - gt[r["i"]] / f.dt[r["i"]]) for r in rows[:-5]]
                    ),
                    end_speed=abs(rows[-6]["pred"] - gt[end - 1] / f.dt[end - 1]),
                    available=np.sum(k["eligible"][end : end + 5].any(1)),
                    first=first,
                    accepted=len(good),
                    wrong=wrong,
                )
            )
    return out


if __name__ == "__main__":
    out = []
    stats = []
    for n, drifting in [(n, d) for n in NAMES for d in (0, 1, 2)]:
        results = measure(n, drifting)
        out += results
        for t in [1, 2, 2.5]:
            rows = [r for r in results if r["target"] == t]
            stats.append(
                dict(
                    route=n,
                    trend=int(drifting),
                    seconds=t,
                    N=len(rows),
                    mae=np.mean([r["mae_speed"] for r in rows]),
                    end_mae=np.mean([r["end_speed"] for r in rows]),
                    available=sum(r["available"] > 0 for r in rows),
                    recovered=sum(r["first"] >= 0 for r in rows),
                    accepted=sum(r["accepted"] for r in rows),
                    wrong=sum(r["wrong"] for r in rows),
                )
            )
    save("gaps", out)
    save("gap_stats", stats)
