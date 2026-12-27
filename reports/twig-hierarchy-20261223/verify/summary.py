from collect import ROUTES
from experiment import save
from ape_metric import pairs, norm
from scipy.spatial.transform import Rotation
import csv, numpy as np


def read(name):
    with open(name + ".csv") as stream:
        return list(csv.DictReader(stream))


def metrics(n, m):
    z = np.load("data/" + n + ".npz")
    p = np.load("ct/" + n + "-" + m + ".npz")["path"]
    j, i = pairs(p[:, 0], z["gt"])
    gt = z["gt"][i, 1:4]
    est = p[j, 1:4].copy()
    if "lever" in z:
        est += Rotation.from_quat(p[j, 4:8]).apply(z["lever"])
    time = p[j, 0]
    k = time.searchsorted(time + 10)
    s = np.flatnonzero(k < len(time))
    s = s[time[k[s]] - time[s] < 10.3]
    a = norm(est[k[s]] - est[s])
    d = norm(gt[k[s]] - gt[s])
    valid = d > 5
    error = a[valid] / d[valid] - 1
    return dict(
        chords=len(error),
        scale_rms=100 * np.sqrt(np.mean(error**2)),
        scale_med=100 * np.median(error),
        scale_mae=100 * np.mean(abs(error)),
    )


if __name__ == "__main__":
    records = read("results") + read("diagnostic") + read("direct") + read("transfer")
    rows = []
    for n in ROUTES + ["klt-m3ed"]:
        items = [r for r in records if r["route"] == n]
        if n != "klt-m3ed":
            items = read("ct/" + n + "-audit") + items
        assert (
            items[0]["model"] == "base" and len(set(r["checksum"] for r in items)) == 1
        )
        for r in items:
            r.update(metrics(n, r["model"]))
            for k in ["ape", "p95", "along10", "across10", "scale_rms", "scale_mae"]:
                r[k + "_pct"] = 100 * (float(r[k]) / float(items[0][k]) - 1)
            rows.append(r)
    save("metrics", rows)
    agg = []
    for m in dict.fromkeys(r["model"] for r in rows):
        sub = [r for r in rows if r["route"] in ROUTES[:4] and r["model"] == m]
        if len(sub) != 4:
            continue
        means = {k: np.mean([r[k] for r in sub]) for k in rows[0] if k.endswith("_pct")}
        agg.append(dict(model=m, wins=sum(r["ape_pct"] < 0 for r in sub), **means))
        print(m, *(round(v, 2) for v in means.values()))
    save("average", agg)
    for r in rows:
        if r["model"] in ("base", "pair_cross", "both", "centre"):
            print(
                r["route"],
                r["model"],
                *(
                    round(float(r[k]), 4)
                    for k in (
                        "ape",
                        "p95",
                        "along10",
                        "across10",
                        "scale_rms",
                        "scale_med",
                        "scale_mae",
                    )
                ),
            )
    a, b = [np.load("ct/m3ed-" + m + ".npz")["path"] for m in ("zero", "centre")]
    print("zero max difference", abs(a - b).max())
    np.testing.assert_allclose(a, b, rtol=0, atol=1.0e-6)
