"""Flag unreliable triangulation using only the prefix, then inspect LiDAR."""

from pathlib import Path
import numpy as np
from compare import roc
from study import save


def risk(x):
    own = x["d_own"]
    d = x["d_stereo"]

    def gap(y):
        return np.abs(np.log(np.maximum(y, 0.5) / own))

    # Missing evidence always falls back to the original disparity, never to the label.
    def back(y):
        return np.where(np.isfinite(y), y, d)

    return dict(
        stereo=gap(d),
        repeat=gap(back(x["again"])),
        aggregate=gap(x["d_median"]),
        near=gap(back(x["near"])),
        plane=gap(back(x["plane"])),
        consensus=gap(
            np.median(np.stack([d, back(x["again"]), back(x["plane"])]), axis=0)
        ),
    )


def points(path, start, end):
    z = dict(np.load(path))
    # Scores and proposed depths are fixed before the endpoint is opened.
    score = risk(z)
    nxt = dict(np.load(str(path)[:-5] + str(end) + ".npz"))
    common, i, j = np.intersect1d(z["id"], nxt["id"], return_indices=True)
    mask = np.isfinite(nxt["truth"][j])
    i = i[mask]
    j = j[mask]
    return dict(
        **{k: v[i] for k, v in score.items()},
        error=abs(nxt["truth"][j] / nxt["d_own"][j] - 1),
        median_error=abs(nxt["truth"][j] / nxt["d_median"][j] - 1),
        stereo_error=abs(nxt["truth"][j] / nxt["d_stereo"][j] - 1),
    )


def run():
    stats = []
    for start, end in [(2, 4), (2, 6), (4, 6), (4, 4)]:
        data = {
            p.stem.split("-")[0]: points(p, start, end)
            for p in Path("calc").glob("*-first" + str(start) + ".npz")
        }
        for group in ["car", "spot"] + sorted(data):
            keys = [
                k
                for k in sorted(data)
                if group == k
                or (group == "car" and not k.startswith("spot"))
                or (group == "spot" and k.startswith("spot"))
            ]
            a = {k: np.concatenate([data[n][k] for n in keys]) for k in data[keys[0]]}
            e = a["error"]
            bad = e > 0.2
            for k, r in a.items():
                if "error" in k:
                    continue
                for pct in [10, 20, 30]:
                    high = r > np.log(1 + pct / 100)
                    fused = np.where(high, a["median_error"], e)
                    stats.append(
                        dict(
                            start=start,
                            end=end,
                            group=group,
                            method=k,
                            pct=pct,
                            N=len(e),
                            bad=bad.sum(),
                            auc=roc(r, bad),
                            flagged=high.sum(),
                            caught=(high & bad).sum(),
                            before=np.median(e),
                            after=np.median(fused),
                            p90=np.percentile(fused, 90),
                            after_bad=sum(fused > 0.2),
                            only_stereo=sum(a["stereo_error"] > 0.2),
                            only_median=sum(a["median_error"] > 0.2),
                        )
                    )
    save("risk", stats)


if __name__ == "__main__":
    run()
