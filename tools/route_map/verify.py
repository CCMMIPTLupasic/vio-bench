"""Metrics from frozen queries. Frame coverage and GT coverage are separate."""

import json
from pathlib import Path

import numpy as np
from tools.route_map.evaluate import align, get_align, matched, rmse, sensor
from tools.route_map.fusion import fuse, qualified
from tools.route_map.score import metrics

NAMES = ("park", "garden", "summer", "winter", "m3ed", "rosario")


def slides(n, tr, lever):
    z = np.load("common.npz")
    gt = z[n]
    pos = sensor(tr[:, 1:8], lever)
    data = np.array([np.interp(gt[:, 0], tr[:, 0], x) for x in pos.T]).T
    assert gt[:, 0].min() >= tr[0, 0] and gt[:, 0].max() <= tr[-1, 0]
    R, b = align(data, gt[:, 1:4])
    return rmse(
        np.linalg.norm(np.einsum("ni,ij->nj", data, R) + b - gt[:, 1:4], axis=1)
    )


def tail():
    tr, gt, l, R, b = get_align("park")
    z = np.load("tail.npz")
    a = z["out"]
    assert np.array_equal(a[:, 1], np.arange(3900, 4380))
    assert a[0, 2] > tr[-1, 0]
    ids, y = matched(gt[gt[:, 0] >= a[0, 2]], a[:, 2])
    keep = np.array(list(map(qualified, a)))
    v = keep[ids]
    e = np.linalg.norm(sensor(a[ids[v], 3:], l) @ R + b - y[v], axis=1)
    np.savetxt("park_localized.txt", a[keep, 2:10], fmt="%.17g")
    np.savez("tail_eval.npz", ids=ids, truth=y, success=v, errors=e)
    gaps = np.diff(np.r_[a[0, 2], a[keep, 2], a[-1, 2]])
    return dict(
        queries=len(a),
        poses=int(keep.sum()),
        gt=len(ids),
        gt_poses=int(v.sum()),
        rmse=rmse(e),
        median=np.median(e),
        p95=np.percentile(e, 95),
        max=np.max(e),
        worst_frame=int(a[ids[v][np.argmax(e)], 1]),
        max_gap=max(gaps),
        over1=int(sum(e > 1)),
        ms=np.percentile(z["times"] * 1000, [50, 95, 100]).tolist(),
    )


def stats(n):
    tr, gt, l, R, b = get_align(n)
    z = np.load(n + "_replay.npz")
    rows = z["out"]
    m = np.load(n + "_map.npz")
    t = np.loadtxt(n + "_feedback.txt")
    assert np.all(t[:, 0] == tr[:, 0]) and np.all(t[:, 4:8] == tr[:, 4:8])
    f, epochs = fuse(tr, rows)
    assert np.array_equal(f, t) and np.array_equal(epochs, z["steps"])
    t, _ = fuse(tr, rows, smooth=True)
    np.savetxt(n + "_smooth.txt", t, fmt="%.17g")
    a = metrics(tr, gt, l, R, b)
    v = metrics(t, gt, l, R, b)
    a["common"] = slides(n, tr, l)
    v["common"] = slides(n, t, l)
    raw = metrics(f, gt, l, R, b)
    raw["common"] = slides(n, f, l)
    return dict(
        base=a,
        route=v,
        raw=raw,
        queries=len(rows),
        located=int(sum(map(qualified, rows))),
        updates=len(z["steps"]),
        timing_ms=np.percentile(z["times"] * 1000, [50, 95, 100]).tolist(),
        keyframes=int(m["m"]),
        observations=int(sum(m["label"] > 0)),
        triangulated=int(sum(m["label"] == 2)),
        delay={
            str(d): metrics(fuse(tr, rows, delay=d, smooth=True)[0], gt, l, R, b)["ape"]
            for d in (0.0, 0.2, 0.5, 1.0, 2.0)
        },
    )


if __name__ == "__main__":
    result = {"tail": tail()}
    for n in NAMES:
        if Path(n + "_replay.npz").exists():
            result[n] = stats(n)
    print(json.dumps(result, indent=1))
    Path("final.json").write_text(json.dumps(result, indent=1))
