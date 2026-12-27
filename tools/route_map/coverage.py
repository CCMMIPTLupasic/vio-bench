"""Metrics and masks for the extra Park frames. Never interpolate where tracking fails."""

import json
from pathlib import Path

import numpy as np
from tools.route_map.evaluate import get_align, matched, rmse, sensor
from tools.route_map.fusion import qualified


def summarize():
    tr, gt, lever, R, b = get_align("park")
    a = np.load("tail.npz")["out"]
    direct = a[:, 2:10].copy()
    direct[[not qualified(row) for row in a], 1:] = np.nan
    ids, truth = matched(gt[gt[:, 0] >= a[0, 2]], a[:, 2])
    tracks = np.load("trk.npz")
    outputs = {"direct": direct, **{k: tracks[k][:, :8] for k in tracks.files}}
    results = {}
    errors = {}
    masks = {}
    for k, t in outputs.items():
        np.testing.assert_array_equal(t[:, 0], a[:, 2])
        good = np.isfinite(t[:, 1:]).all(axis=1)
        masks[k] = good
        ok = good[ids]
        x = sensor(t[ids[ok], 1:], lever)
        err = np.full(len(ids), np.nan)
        e = np.linalg.norm(np.einsum("ni,ij->nj", x, R) + b - truth[ok], axis=1)
        err[ok] = e
        errors[k] = err
        gaps = np.diff(np.r_[t[0, 0], t[good, 0], t[-1, 0]])
        data = dict(
            poses=int(good.sum()),
            n=len(t),
            paired=int(ok.sum()),
            n_gt=len(ids),
            rmse=rmse(e),
            median=np.median(e),
            p95=np.percentile(e, 95),
            max=e.max(),
            max_gap=gaps.max(),
        )
        if k != "direct":
            data["tracking_ms"] = np.percentile(
                tracks[k][:, 9] * 1e3, [50, 95]
            ).tolist()
            np.savetxt("park_tracked_" + k + ".txt", t[good], fmt="%.17g")
            both = ok & np.isfinite(errors["direct"])
            data["common"] = dict(
                n=int(both.sum()),
                direct=rmse(errors["direct"][both]),
                tracked=rmse(err[both]),
            )
        results[k] = data
    np.savetxt(
        "park_coverage.csv",
        np.column_stack([a[:, 1], a[:, 2], *masks.values()]),
        delimiter=",",
        header="frame,seconds,direct," + ",".join("track_" + k for k in tracks.files),
        comments="",
        fmt=["%d", "%.9f"] + ["%d"] * len(outputs),
    )
    np.savez("park_tail_errors.npz", ids=ids, **errors)
    Path("coverage.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    summarize()
