from collect import ROUTES
from experiment import save
from fit import score, bins, training
import csv, numpy as np


def read(name):
    return list(csv.DictReader(open(name + ".csv")))


rows = []
buckets = []
out = read("results") + read("relative")
for n in ROUTES:
    ref = read("ct/" + n + "-audit")[0]
    items = [ref] + [r for r in out if r["route"] == n]
    assert len(set(r["checksum"] for r in items)) == 1
    assert len(items) == (11 if n in ROUTES[:4] else 8)
    for r in items:
        z = {
            k: r[k]
            for k in [
                "route",
                "model",
                "poses",
                "paired",
                "packets",
                "used",
                "coverage",
                "ape",
                "p95",
                "along2",
                "across2",
                "along10",
                "across10",
            ]
        }
        for k in ("ape", "p95", "along10", "across10"):
            z[k + "_pct"] = 100 * (float(r[k]) / float(ref[k]) - 1)
        rows.append(z)
    x = np.load("labels/" + n + ".npy")
    model = np.load("models/" + n + ".npz")
    assert model["train"].tolist() == training(n)
    idx = bins(x[:, 2:8], "centre")
    for b in np.unique(idx):
        s, t, p = model["centre"][b]
        buckets.append(
            dict(
                route=n,
                bin=b,
                sd_along=s,
                sd_cross=t,
                **score(x[idx == b], model["centre"], "centre"),
            )
        )
save("metrics", rows)
save("buckets", buckets)
overall = []
for m in dict.fromkeys(r["model"] for r in rows):
    sel = [r for r in rows if r["model"] == m and r["route"] in ROUTES[:4]]
    stats = [
        r for r in read("calibration") if r["model"] == m and r["route"] in ROUTES[:4]
    ]
    agg = dict(model=m, wins=sum(r["ape_pct"] < 0 for r in sel))
    for k in ["ape_pct", "p95_pct", "along10_pct", "across10_pct"]:
        agg[k] = np.mean([r[k] for r in sel])
    for k in ["nll", "along_brier", "cross_brier"]:
        agg[k] = np.mean([float(r[k]) for r in stats]) if stats else ""
    overall.append(agg)
    print(
        m,
        [round(r["ape_pct"], 2) for r in sel],
        *(round(v, 5) for v in list(agg.values())[2:] if v != ""),
    )
save("average", overall)
