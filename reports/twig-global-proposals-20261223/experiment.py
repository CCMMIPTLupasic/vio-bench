from pathlib import Path
import numpy as np, csv
from proposals import candidates, check, norm


def run(path, side, offset, limit, mode):
    z = np.load(path)
    K = z["K"]
    R = z["R"]
    arm = R @ z["lever"] - z["lever"]
    n, packet, j = path.stem.split("_")
    x, y = (z["ct"], z["short"]) if mode == "ct" else (z["short"], z["ct"])
    t, groups = candidates(x, K, R, side, offset, limit)
    steps = norm(t + arm)
    scores = check(y, K, R, t) if len(t) else np.array([])
    choose = lambda a: steps[a.argmin()] if len(a) else np.nan
    row = dict(
        packet=int(packet),
        j=int(j),
        source=mode,
        side=side,
        offset=offset,
        limit=limit,
        local=groups,
        N=len(t),
        first=steps[0] if len(t) else np.nan,
        second=steps[1] if len(t) == 2 else np.nan,
        other=choose(scores),
        zero=choose(steps),
        stop_supported=int(np.any(steps <= 0.04)),
    )
    row["truth"] = float(np.load(path.with_name(path.stem + "_truth.npy")))
    return row


def save(name, rows):
    with open(name + ".csv", "w") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


def summarize(rows, case):
    y = np.array([r["truth"] for r in rows])
    lim = np.maximum(0.05, 0.3 * y)
    a = rows[0]
    result = dict(
        case=case,
        **{k: a[k] for k in ("source", "side", "offset", "limit")},
        N=len(y),
        empty=sum(r["N"] == 0 for r in rows),
        two=sum(r["N"] == 2 for r in rows),
    )
    good = np.zeros(len(y), bool)
    for m in ["first", "second", "other", "zero"]:
        e = abs(np.array([r[m] for r in rows]) - y)
        good |= e <= lim
        result[m + "_ok"] = sum(e <= lim)
        result[m + "_mae_mm"] = 1000 * np.nanmean(e) if np.isfinite(e).any() else np.nan
    result["any_ok"] = good.sum()
    return result


if __name__ == "__main__":
    allrows = []
    summary = []
    for mode in ("ct", "short"):
        for side, offset, limit in [
            (80, 0, 2),
            (80, 0, 1),
            (80, 40, 2),
            (60, 0, 2),
            (100, 0, 2),
        ]:
            rows = [
                run(f, side, offset, limit, mode)
                for f in sorted(Path("inputs").glob("*.npz"))
            ]
            allrows += rows
            for scene in ("shadow", "control"):
                summary.append(
                    summarize(
                        [
                            r
                            for r in rows
                            if (r["packet"] in [769, 805]) == (scene == "shadow")
                        ],
                        scene,
                    )
                )
    save("steps", allrows)
    save("summary", summary)
