"""Recompute both profiles with the same observations and fixed support."""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import csv, sys
from full import replay
from analyze_run import align, pairs

root = Path(__file__).parent
routes = "m3ed winter summer rosario park garden".split()


def load(n, mode):
    with np.load(root / "records" / (n + ".npz"), allow_pickle=False) as z:
        a = {k: z[k] for k in ("T", "K", "gt", "lever", "rates", "stamps", "acc")}
        a.update(
            {
                k: z[mode + "_" + k]
                for k in ("at", "head", "native", "projected", "edges", "pairs")
            }
        )
        obs = z["obs"]
        a["obs"] = {
            k: obs[i:j] for k, i, j in zip(z["keys"], z["cuts"][:-1], z["cuts"][1:])
        }
    return a


def delta(a, p):
    j, i = pairs(p[:, 0], a["gt"])
    x = p[j, 1:4] + Rotation.from_quat(p[j, 4:]).apply(a["lever"])
    y = a["gt"][i, 1:4]
    return p[j, 0] - p[j[0], 0], align(x, y) - y, y


def rms(x):
    return np.sqrt(np.mean(np.sum(x * x, axis=1)))


def norm(x):
    return np.linalg.norm(x, axis=1)


def score(n, a, p, y):
    t, e, v = delta(a, p)
    res = dict(
        poses=len(p),
        paired=len(t),
        ape=rms(e),
        settled=rms(delta(a, y)[1]),
        end=np.linalg.norm(e[-1] - e[0]),
        p95=np.percentile(norm(e), 95),
    )
    for interval in (2, 10, 30):
        k = t.searchsorted(t + interval)
        s = np.flatnonzero(k < len(t))
        s = s[(t[k[s]] - t[s]) < (interval + 0.3)]
        diff = e[k[s]] - e[s]
        gt = v[k[s]] - v[s]
        valid = norm(gt) > 0.5
        direction = gt[valid] / norm(gt[valid])[:, None]
        longitudinal = direction * np.sum(diff[valid] * direction, axis=1)[:, None]
        res["step" + str(interval)] = np.mean(abs(norm(diff + gt) - norm(gt)))
        res["vector" + str(interval)] = norm(diff).mean()
        res["along" + str(interval)] = rms(longitudinal)
        res["across" + str(interval)] = rms(diff[valid] - longitudinal)
    return res, np.c_[t, e]


def compare(n, verify=False):
    rows = []
    for mode in ("main", "wide"):
        a = load(n, mode)
        for profile in ("balanced-horizon", "balanced-tilt"):
            p, y, h = replay(a, profile)
            if verify:
                saved = np.load(root / (n + "-" + mode + "-" + profile + ".npz"))
                for k, r in zip(("p", "y", "h"), (p, y, h)):
                    np.testing.assert_allclose(r, saved[k], rtol=0.0, atol=2.0e-6)
            else:
                np.savez_compressed(
                    root / (n + "-" + mode + "-" + profile + ".npz"), p=p, y=y, h=h
                )
            np.testing.assert_array_equal(p[:, 0], a["head"][:, 0])
            assert np.isfinite(p).all()
            scores, trace = score(n, a, p, y)
            if profile == "balanced-horizon":
                first = trace
                b = scores
            else:
                np.testing.assert_array_equal(trace[:, 0], first[:, 0])
                t = trace[:, 0]
                idx = (t // 10).astype(int)
                windows = [
                    idx == j for j in np.unique(idx) if np.ptp(t[idx == j]) >= 9.0
                ]
                res = dict(
                    ds=n,
                    mode=mode,
                    **{"base_" + k: v for k, v in b.items()},
                    **scores,
                    better=sum(rms(first[m, 1:]) > rms(trace[m, 1:]) for m in windows),
                    windows=len(windows),
                    gain_pct=100 * (1 - scores["ape"] / b["ape"]),
                    max_degrees=norm(h[:, 2:]).max() * 180 / np.pi,
                )
                print(
                    n,
                    mode,
                    *[
                        round(res[k], 6)
                        for k in (
                            "base_ape",
                            "ape",
                            "gain_pct",
                            "base_end",
                            "end",
                            "better",
                            "windows",
                        )
                    ],
                    flush=True,
                )
                rows.append(res)
    return rows


if __name__ == "__main__":
    args = sys.argv[1:]
    names = [v for v in args if v in routes] or routes
    rows = [r for n in names for r in compare(n, "--verify" in args)]
    if "--verify" in args:
        old = list(csv.DictReader((root / "scores.csv").open()))
        for r, q in zip(rows, [x for x in old if x["ds"] in names]):
            np.testing.assert_allclose(
                [float(q[k]) for k in list(r)[2:]],
                [r[k] for k in list(r)[2:]],
                rtol=1.0e-5,
                atol=2.0e-5,
            )
    else:
        with (root / ((names[0] + "-" if len(names) == 1 else "") + "scores.csv")).open(
            "w"
        ) as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)
