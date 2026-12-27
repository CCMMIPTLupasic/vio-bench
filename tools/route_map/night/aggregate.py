"""Audit playback metrics and score held-out tails using only the actual map prefix for alignment."""

import csv
import json
import sys

import numpy as np
from tools.route_map.evaluate import align, rmse, sensor
from tools.route_map.night.protocol import P, cases
from tools.route_map.night.scoring import Scores

MODES = ("base", "map", "rotation", "slow")


def detail(n, pct, stride, c, score):
    tag = f"bench_{n}_{pct}_{stride}_{c}"
    d = json.loads((P / (tag + ".json")).read_text())
    m = json.loads((P / f"{n}_{pct}_{stride}_map.json").read_text())
    assert d["pace"] and d["n"] == d["completed"] + d["skipped"]
    with np.load(P / (tag + ".npz")) as z:
        tr = score.tr
        i = score.ids
        y = score.y
        before = i <= m["last"]
        after = tr[i, 0] >= tr[m["last"], 0] + 15
        R, t = align(sensor(tr[i[before], 1:8], score.lever), y[before])
        out = dict(
            dataset=n,
            permille=pct,
            stride=stride,
            condition=c,
            last=m["last"],
            size=m["size"],
            frames=m["frames"],
            n=d["n"],
            hits=d["accepted"],
            skipped=d["skipped"],
            stale=d["stale"],
            p95ms=d["timing"][1],
            elapsed=d["elapsed"],
            post=int(after.sum()),
            late=int((z["events"][:, 0] < 0).sum()),
        )
        for k in MODES:
            x = tr if k == "base" else z[k]
            np.testing.assert_array_equal(
                x[tr[:, 0] < tr[m["last"], 0] + 15],
                tr[tr[:, 0] < tr[m["last"], 0] + 15],
            )
            p = sensor(x[i, 1:8], score.lever)
            A, b = align(p, y)
            e = rmse(np.linalg.norm(np.einsum("ij,jk->ik", p, A) + b - y, axis=1))
            np.testing.assert_allclose(d[k]["ape"], e, atol=1.0e-10)
            out[k + "_ape"] = e
            out[k + "_common"] = d[k]["common"]
            out[k + "_tail"] = rmse(
                np.linalg.norm(
                    np.einsum("ij,jk->ik", p[after], R) + t - y[after], axis=1
                )
            )
            out[k + "_updates"] = d[k].get("n", 0)
    return out


def compare(g, k, h, metric):
    a = np.array([v[k + "_" + metric] for v in g])
    b = np.array([v[h + "_" + metric] for v in g])
    return dict(
        wins=int((a < b - 1e-6).sum()),
        loss=int((a > b + 1e-6).sum()),
        median_change=np.median(a - b),
        min_change=np.min(a - b),
        max_change=np.max(a - b),
        median=np.median(a),
    )


def report(partial=False):
    scores = {n: Scores(n) for n in ("park", "garden")}
    rows = []
    for stage in ("support", "conditions"):
        for n, p, s, c in cases(stage):
            if partial and not (P / f"bench_{n}_{p}_{s}_{c}.json").is_file():
                continue
            rows.append(detail(n, p, s, c, scores[n]))
    with (P / "scheduled.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for n in scores:
        for c in ("original", "blur", "exposure", "occluded", "all"):
            g = [
                v
                for v in rows
                if v["dataset"] == n and (c == "all" or v["condition"] == c)
            ]
            if not g:
                continue
            d = dict(
                runs=len(g),
                **{
                    k: sum(v[k] for v in g)
                    for k in ["n", "hits", "skipped", "stale", "late", "elapsed"]
                },
            )
            for k, h in [
                ("map", "base"),
                ("slow", "base"),
                ("rotation", "base"),
                ("slow", "map"),
            ]:
                for m in ["ape", "tail", "common"]:
                    d[k + "_" + h + "_" + m] = compare(g, k, h, m)
            summary[n + "_" + c] = d
            print(
                n,
                c,
                len(g),
                d["hits"],
                d["n"],
                *[
                    str(d[q]["wins"]) + "/" + str(d[q]["loss"])
                    for q in [
                        "map_base_ape",
                        "slow_base_ape",
                        "slow_map_ape",
                        "slow_base_tail",
                    ]
                ],
            )
    (P / "scheduled.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    report("--partial" in sys.argv)
