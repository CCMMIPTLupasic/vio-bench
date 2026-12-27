"""Frozen CPU transitions. Error of sensor displacement, not trajectory APE."""

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[3] / "vio-track-influence"))
from tools.track_influence.paired import (
    CASES,
    Pair,
    damage,
    estimate,
    fit_groups,
    initial_pose,
    metric_points,
    read_case,
    sensor_displacement,
    spread,
    write_csv,
)

methods = [
    "unit",
    "native",
    "shuffle",
    "rotated",
    "isotropic",
    "amplified",
    "soft",
    "external",
]


def variants(C, valid_count, rng):
    # Reassign only among points having the same revision count.
    shuf = C.copy()
    for count in np.unique(valid_count):
        g = np.flatnonzero(valid_count == count)
        shuf[g] = C[rng.permutation(g)]
    R = np.array([[0.0, -1.0], [1.0, 0.0]])
    scale = 0.5 * np.trace(C, axis1=1, axis2=2)
    soft = 1 / (1 + scale)
    return dict(
        unit=(np.zeros_like(C), 1.0),
        native=(C, 1.0),
        shuffle=(shuf, 1.0),
        rotated=(R @ C @ R.T, 1.0),
        isotropic=(scale[:, None, None] * np.eye(2), 1.0),
        amplified=(16 * C, 1.0),
        soft=(C, soft),
        external=(np.zeros_like(C), soft),
    )


def batch(d):
    cv2.setNumThreads(1)
    K = d["K"]
    n = len(d["rho"])
    rows = []
    for rep in range(16):
        rng = np.random.default_rng([20261215, rep, CASES.index(d["ds"]), d["k"]])
        order = rng.permutation(n)
        theta = rng.uniform(-np.pi, np.pi, n)
        dirs = np.column_stack([np.cos(theta), np.sin(theta)])
        for kind in ["clean", "transient", "persistent"]:
            tr = (
                d["xy"]
                if kind == "clean"
                else damage(d["xy"][:, order], dirs, round(0.25 * n), 10, kind)[
                    :, np.argsort(order)
                ]
            )
            pair = Pair(
                d["source"],
                tr[-1],
                d["rho"],
                d["P"],
                np.empty((0, 3)),
                np.empty(0),
                1.0,
            )
            row = dict(ds=d["ds"], k=d["k"], rep=rep, kind=kind, ok=False)
            row.update({name: None for name in methods})
            rows.append(row)
            start, ok = initial_pose(pair, K)
            if not ok:
                continue
            X = metric_points(pair, K)
            group, _, split = fit_groups(pair, K, *d["shape"])
            if not split:
                group = np.ones(n)
            C = spread(tr, d["visible"])
            r = np.random.default_rng([813, rep, CASES.index(d["ds"]), d["k"]])
            for name, (cov, w) in variants(C, d["visible"].sum(0), r).items():
                if kind == "clean" and rep > 0 and name != "shuffle":
                    row[name] = rows[0][name]
                    continue
                pose = estimate(X, tr[-1], K, start, cov, group * w, True)
                row[name] = 1000 * abs(
                    sensor_displacement(pose[:3, :3], pose[:3, 3], d["lever"])
                    - d["truth"]
                )
            row["ok"] = True
    return rows


def analyze(rows):
    results = {}
    for kind in ["clean", "transient", "persistent"]:
        subset = [r for r in rows if r["kind"] == kind]
        cells = {}
        for r in subset:
            if r["ok"]:
                cells.setdefault((r["ds"], r["k"]), []).append([r[m] for m in methods])
        paired = {key: np.mean(values, axis=0) for key, values in cells.items()}
        arr = {
            ds: np.stack([v for k, v in paired.items() if k[0] == ds]) for ds in CASES
        }
        rng = np.random.default_rng(20261215)
        boot = np.mean(
            [
                a[rng.integers(len(a), size=(5000, len(a)))].mean(axis=1)
                for a in arr.values()
            ],
            axis=0,
        )
        data = np.stack([a.mean(axis=0) for a in arr.values()])
        avg = data.mean(axis=0)

        def contrast(i, j):
            return dict(
                diff_mm=float(avg[i] - avg[j]),
                interval_mm=np.percentile(
                    boot[:, i] - boot[:, j], [2.5, 97.5]
                ).tolist(),
                wins=int((data[:, i] < data[:, j]).sum()),
            )

        result = dict(
            pairs=len(paired),
            failed_draws=sum(not r["ok"] for r in subset),
            n_draws=len(subset),
            by_record_mm={ds: dict(zip(methods, row)) for ds, row in zip(CASES, data)},
            mean_mm=dict(zip(methods, avg)),
            vs_unit={m: contrast(i, 0) for i, m in enumerate(methods[1:], 1)},
            vs_native={m: contrast(i, 1) for i, m in enumerate(methods) if i != 1},
        )
        results[kind] = result
        print(kind, len(paired), result["failed_draws"], np.round(avg, 4), flush=True)
    return results


if __name__ == "__main__":
    data = []
    for ds in CASES:
        cases, _, _ = read_case(
            here.parents[2] / "vio-gpu-session-20261211",
            here.parent / "revisions.zip",
            ds,
        )
        data.extend(cases)
    assert len(data) == 153
    rows = []
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i, b in enumerate(pool.map(batch, data)):
            rows.extend(b)
            if i % 25 == 0:
                print("pairs processed", i + 1, flush=True)
    write_csv(here / "local.csv", rows)
    previous = {
        (r["ds"], int(r["k"])): r
        for r in csv.DictReader(open(here.parent / "stress.csv"))
        if r["kind"] == "clean"
    }
    for r in rows:
        if r["kind"] == "clean" and r["ok"]:
            for m, orig in [("unit", "groups"), ("native", "full")]:
                assert abs(float(previous[r["ds"], r["k"]][orig]) * 1000 - r[m]) < 1e-5
    (here / "local.json").write_text(
        json.dumps(analyze(rows), indent=2, allow_nan=False)
    )
