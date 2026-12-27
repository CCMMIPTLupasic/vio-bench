"""No labels in candidate choice. Reference measurements enter the metrics only."""

import csv
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from study import save
from collections import defaultdict


def rule(d, x, r):
    valid = np.isfinite(r)
    score = np.where(valid, abs(d - r) - abs(x - r), np.nan)
    return score, np.where(score > 0, x, d)


def choices(z):
    d = z["d_stereo"]
    x = z["d_own"]
    median = z["d_median"]
    scores = {}
    est = {}
    for k in ["plane", "near", "again"]:
        scores[k], est[k] = rule(d, x, z[k])
    # Agreement of repeat and neighbours. Abstain on contradictory evidence.
    a, b = scores["plane"], scores["again"]
    scores["both"] = np.where(a * b > 0, (a + b) / 2, np.nan)
    est["both"] = np.where(scores["both"] > 0, x, d)
    est["guard"] = np.where((b > 0) & (abs(x - z["again"]) <= 0.5), x, d)
    # Safeguarded triangulation affects only half of the result, after robust stereo fusion.
    est["blend"] = np.where(
        np.isfinite(z["again"]) & (abs(x - z["again"]) <= 0.5), (median + x) / 2, median
    )
    return scores, est


def split(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def roc(score, label):
    n = label.sum()
    if not n or n == len(label):
        return np.nan
    return (rankdata(score)[label].sum() - n * (n + 1) / 2) / (n * (len(score) - n))


def summarize_injections():
    with open("injected.csv") as fp:
        rows = list(csv.DictReader(fp))
    out = []
    keys = ["age", "group", "method", "drift", "delta"]
    for group in ["all", "car", "spot", "m3ed"]:
        sub = [
            r
            for r in rows
            if group == "all"
            or (group == "car" and not r["clip"].startswith("spot"))
            or (group == "spot" and r["clip"].startswith("spot"))
            or r["clip"] == group
        ]
        for k, rr in split(sub, keys).items():
            metrics = {
                col: np.mean([float(r[col]) for r in rr])
                for col in ["auc", "depth_ok", "drift_ok", "unmodified"]
            }
            out.append(
                dict(
                    set=group,
                    **dict(zip(keys, k)),
                    clips=len(rr),
                    N=sum(int(r["N"]) for r in rr),
                    eligible=sum(int(r["eligible"]) for r in rr),
                    **metrics,
                )
            )
    save("identification", out)


def summarize_depth():
    out = []
    decisions = []
    projection = []
    same = []

    def stats(e):
        return dict(
            N=len(e),
            median=np.median(e),
            p90=np.percentile(e, 90),
            over10=sum(e > 0.1),
            over20=sum(e > 0.2),
        )

    for age in [2, 4, 6]:
        files = sorted(Path("calc").glob("*-first" + str(age) + ".npz"))
        for name in ["car", "spot", "all"] + [f.stem.split("-")[0] for f in files]:
            sel = [
                dict(np.load(f))
                for f in files
                if name == "all"
                or name == f.stem.split("-")[0]
                or (name == "car" and not f.stem.startswith("spot"))
                or (name == "spot" and f.stem.startswith("spot"))
            ]
            z = {k: np.concatenate([v[k] for v in sel]) for k in sel[0]}
            y = z["truth"]
            mask = np.isfinite(y)
            scores, est = choices(z)
            stereo = abs(y / z["d_stereo"] - 1)
            own = abs(y / z["d_own"] - 1)
            for k, v in {
                **{k[2:]: v for k, v in z.items() if k.startswith("d_")},
                **{"select_" + k: v for k, v in est.items()},
            }.items():
                e = abs(y / v - 1)
                out.append(
                    dict(
                        age=age,
                        group=name,
                        method=k,
                        **stats(e[mask]),
                        wins=sum((e < stereo - 1.0e-10) & mask),
                        losses=sum((e > stereo + 1.0e-10) & mask),
                    )
                )
            for key, score in scores.items():
                for margin in [0, 0.02]:
                    focus = mask & (abs(stereo - own) > margin)
                    use = focus & np.isfinite(score)
                    if not use.any():
                        continue
                    label = stereo[use] > own[use]
                    choice = score[use] > 0
                    decisions.append(
                        dict(
                            age=age,
                            group=name,
                            method=key,
                            margin=margin,
                            possible=focus.sum(),
                            used=use.sum(),
                            own_better=label.sum(),
                            chosen=choice.sum(),
                            won=sum(choice & label),
                            lost=sum(choice & ~label),
                            correct=(label == choice).mean(),
                            auc=roc(score[use], label),
                        )
                    )
        for f in sorted(Path("calc").glob("*" + str(age) + ".npz")):
            z = dict(np.load(f))
            name, part = f.stem[:-1].split("-")
            car = not name.startswith("spot")
            if part == "first" and car:
                m = np.isfinite(z["truth"] + z["e_stereo"])
                if m.any():
                    for k, v in z.items():
                        if not k.startswith("d_"):
                            continue
                        method = k[2:]
                        depth = abs(z["truth"][m] / v[m] - 1)
                        pix = z["e_" + method][m]
                        same.append(
                            dict(
                                clip=name,
                                age=age,
                                method=method,
                                N=m.sum(),
                                depth50=np.median(depth),
                                depth90=np.percentile(depth, 90),
                                px50=np.median(pix),
                                px90=np.percentile(pix, 90),
                            )
                        )
            for k, v in z.items():
                if k.startswith("e_"):
                    e = v[np.isfinite(v)]
                    if len(e):
                        projection.append(
                            dict(
                                clip=name,
                                part=part,
                                group="car" if car else "spot",
                                age=age,
                                method=k[2:],
                                N=len(e),
                                median=np.median(e),
                                p90=np.percentile(e, 90),
                                good=np.mean(e <= 2),
                            )
                        )
    save("depth", out)
    save("decision", decisions)
    save("forecast", projection)
    save("common_subset", same)
    agg = []
    for k, rows in split(projection, ["group", "age", "method"]).items():
        agg.append(
            dict(
                group=k[0],
                age=k[1],
                method=k[2],
                clips=len(rows),
                N=sum(r["N"] for r in rows),
                **{m: np.mean([r[m] for r in rows]) for m in ["median", "p90", "good"]},
            )
        )
    save("forecast_summary", agg)


if __name__ == "__main__":
    summarize_injections()
    summarize_depth()
