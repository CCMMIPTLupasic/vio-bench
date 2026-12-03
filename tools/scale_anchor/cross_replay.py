"""Use frozen graph-rate scale windows on the native-LK stereo-PnP plus project heading trajectory."""

import argparse
import csv
from pathlib import Path
import numpy as np
from anchor_replay import readanchors, calibrate_stereo, replay, interpolate, rigid_rmse


def run(traj, matched, cheap, heavy, out):
    tr = np.loadtxt(traj)
    m = np.loadtxt(matched)
    ts = tr[:, 0]
    xyz = tr[:, 1:4]
    gt = m[:, 4:7]
    f = readanchors(heavy)
    s = readanchors(cheap)
    lookup = {round(a.start, 6): a for a in s}
    late = m[:, 0] >= 60
    rows = []

    def score(name, stride, phase, lag, anchors, extra=0.0):
        p, g, h = replay(ts, xyz, anchors, lag=extra)
        q = interpolate(ts, p, m[:, 0])
        rows.append(
            [
                name,
                stride,
                phase,
                lag,
                len(h),
                g[-1],
                rigid_rmse(q, gt),
                rigid_rmse(q[late], gt[late]),
            ]
        )

    score("control", 0, 0, 0, [])
    score("stereo_first30s", 0, 0, 0, [a for a in s if a.available <= 30])
    for stride in [1, 3, 5, 10]:
        for phase in range(stride):
            sampled = f[phase::stride]
            sampled_s = [
                lookup[round(a.start, 6)]
                for a in sampled
                if round(a.start, 6) in lookup
            ]
            score("stereo", stride, phase, 0.0, sampled_s)
            for lag in [0.0, 1.8]:
                score("foundation_archive", stride, phase, lag, sampled, lag)
                a = calibrate_stereo(s, f[phase:], stride, lag)
                score("stereo+foundation_archive", stride, phase, lag, a)
    with open(out, "w") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "source",
                "stride",
                "phase",
                "heavy_lag_s",
                "updates",
                "last_gain",
                "APE_m",
                "late_APE_m",
            ]
        )
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["traj", "matched", "cheap", "heavy", "out"]:
        ap.add_argument(k, type=Path)
    a = ap.parse_args()
    run(a.traj, a.matched, a.cheap, a.heavy, a.out)
