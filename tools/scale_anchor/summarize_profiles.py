"""Combine measured wall time, anchor availability/accuracy and scale-only APE on common proxy poses."""

import argparse
import csv
import re
from pathlib import Path
import h5py
import numpy as np
from anchor_replay import readanchors, replay, score_matched, interpolate
from window_scores import load_truth


def evaluate(root, images, gt):
    with h5py.File(images) as f:
        t, truth = load_truth(gt, f["ovc/imu/calib/T_to_prophesee_left"][:])
    proxies = {}
    for name in ("graph", "native"):
        folder = root / (name + "-grid-heading")
        track = np.loadtxt(folder / "control.tum")
        proxies[name] = (track[:, 0], track[:, 1:4], np.loadtxt(folder / "matched.txt"))
    rows = []
    for f in sorted((root / "cost").glob("*.log")):
        text = f.read_text()
        accepted, total, wall = re.search(
            r"accepted (\d+) / (\d+) windows; capture [\d.]+s; wall ([\d.]+)s", text
        ).groups()
        cost_per = float(
            re.search(r"mean per processed step ([\d.]+) ms", text).group(1)
        )
        anchors = readanchors(f.with_suffix(".csv"))
        ratio = []
        for a in anchors:
            if a.start < t[0] or a.end > t[-1]:
                continue
            ref = np.linalg.norm(
                np.diff(interpolate(t, truth, [a.start, a.end]), axis=0)[0]
            )
            if ref > 1:
                ratio.append(a.metres / ref)
        if not ratio:
            continue
        err = 100 * np.abs(np.array(ratio) - 1)
        row = dict(
            profile=f.stem,
            windows=int(total),
            accepted=int(accepted),
            moving_scored=len(ratio),
            median_abs_pct=np.median(err),
            p90_abs_pct=np.percentile(err, 90),
            median_ratio=np.median(ratio),
            wall_s=float(wall),
            ms_per_step=cost_per,
        )
        for name, (ts, xyz, m) in proxies.items():
            pos, g, audit = replay(ts, xyz, anchors)
            ctrl, corrected = score_matched(m, ts, xyz, pos)
            row.update(
                {
                    name + "_control": ctrl,
                    name + "_ape": corrected,
                    name + "_updates": len(audit),
                }
            )
        rows.append(row)
    with (root / "cost-summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    ap.add_argument("images")
    ap.add_argument("gt")
    a = ap.parse_args()
    evaluate(a.results, a.images, a.gt)
