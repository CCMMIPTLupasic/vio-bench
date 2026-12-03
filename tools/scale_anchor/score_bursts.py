"""Evaluate sparse 1.8 s anchor CSVs on a second M3ED recording, including failed windows."""

import argparse
import csv
from pathlib import Path
import h5py
import numpy as np
from anchor_replay import interpolate, readanchors
from window_scores import load_truth


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images")
    ap.add_argument("ground")
    ap.add_argument("output")
    ap.add_argument("estimates", nargs="+")
    a = ap.parse_args()
    with h5py.File(a.images) as f:
        t, p = load_truth(a.ground, f["ovc/imu/calib/T_to_prophesee_left"][:])
        ts = f["ovc/ts"][:] * 1e-6
        windows = [(ts[i], ts[i + 45]) for i in f["starts"][:]]
    rows = []
    for path in a.estimates:
        lookup = {round(w.start, 6): w for w in readanchors(path)}
        for x, y in windows:
            if x < t[0] or y > t[-1]:
                continue
            gt = np.linalg.norm(np.diff(interpolate(t, p, [x, y]), axis=0)[0])
            found = lookup.get(round(x, 6))
            rows.append(
                dict(
                    method=Path(path).stem,
                    start_s=x,
                    end_s=y,
                    gt_m=gt,
                    measured_m=found.metres if found else "",
                    ratio=found.metres / gt if found and gt > 1 else "",
                )
            )
    with open(a.output, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for name in sorted({r["method"] for r in rows}):
        v = [r for r in rows if r["method"] == name and r["gt_m"] > 1]
        ratios = np.array([r["ratio"] for r in v if r["ratio"] != ""])
        if len(ratios):
            print(
                name,
                len(ratios),
                "/",
                len(v),
                "median,p90 abs %",
                np.round(100 * np.percentile(abs(ratios - 1), [50, 90]), 3),
                "median ratio",
                round(np.median(ratios), 4),
            )
        else:
            print(name, "no measurable moving windows")


if __name__ == "__main__":
    main()
