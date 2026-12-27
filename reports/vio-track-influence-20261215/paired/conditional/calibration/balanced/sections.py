"""Audit where APE changes, with a second check independent of global translation."""

from analyze_run import align, pairs
from scipy.spatial.transform import Rotation
import numpy as np
import csv, io, zipfile, sys


def evaluate(gt, arm, x):
    j, i = pairs(x[:, 0], gt)
    pos = x[j, 1:4] + Rotation.from_quat(x[j, 4:8]).apply(arm)
    target = gt[i, 1:4]
    t = x[j, 0] - x[j[0], 0]
    e = align(pos, target) - target
    result = dict()
    for seconds in (2, 10, 30):
        k = t.searchsorted(t + seconds)
        s = np.flatnonzero(k < len(t))
        s = s[t[k[s]] - t[s] < seconds + 0.30]

        def norm(diff):
            return np.linalg.norm(diff, axis=1)

        def delta(path):
            return path[k[s]] - path[s]

        diff = abs(norm(delta(pos)) - norm(delta(target)))
        result[f"length_{seconds}s_mae"] = diff.mean()
        result[f"vector_{seconds}s_mae"] = norm(delta(e)).mean()
    result["endpoint_m"] = np.linalg.norm(e[-1] - e[0])
    result["ate_m"] = np.sqrt(np.mean(np.sum(e * e, axis=1)))
    return t, np.sum(e * e, axis=1), result


def load(z, prefix):
    return np.loadtxt(io.BytesIO(z.read(prefix + "live.txt")))


def process(path):
    results = []
    detail = []
    with (
        zipfile.ZipFile("base.zip") as ref,
        zipfile.ZipFile(path) as z,
        open("comparison.csv") as table,
    ):
        for record in csv.DictReader(table):
            n = record["ds"]
            g = np.load(io.BytesIO(ref.read("r3/" + n + ".npz")))
            refpos = load(ref, "r3/" + n + "-full/")
            newpos = load(z, record["run"] + "/" + n + "-" + record["variant"] + "/")
            t, a, first = evaluate(g["gt"], g["lever"], refpos)
            ts, b, second = evaluate(g["gt"], g["lever"], newpos)
            np.testing.assert_array_equal(t, ts)
            np.testing.assert_allclose(
                [first["ate_m"], second["ate_m"]],
                [float(record["base"]), float(record["APE"])],
                atol=1.0e-6,
            )
            bins = (t // 10).astype(int)
            use = []
            for j in np.unique(bins):
                which = bins == j
                if np.ptp(t[which]) >= 9.0:
                    use.append((a[which] - b[which]).mean())
            row = dict(
                ds=n,
                better=int(sum(d > 0 for d in use)),
                windows=len(use),
                better_pct=100 * np.mean(b < a),
                duration=t[-1],
            )
            for h in range(4):
                mask = np.minimum(3, np.floor(t / t[-1] * 4)) == h
                share = np.sum(a[mask] - b[mask]) / len(t)
                detail.append(
                    dict(
                        ds=n,
                        quarter=h + 1,
                        start_s=t[mask][0],
                        end_s=t[mask][-1],
                        count=mask.sum(),
                        ape_base_m=np.sqrt(a[mask].mean()),
                        ape_new_m=np.sqrt(b[mask].mean()),
                        contribution_m2=share,
                    )
                )
            row.update({"base_" + k: v for k, v in first.items()})
            row.update(second)
            results.append(row)
            print(
                n,
                row["better"],
                len(use),
                *[round(100 * (second[k] / v - 1), 2) for k, v in first.items()],
                flush=True,
            )
    for name, rows in [("local.csv", results), ("quarters.csv", detail)]:
        with open(name, "w") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    process(sys.argv[1])
