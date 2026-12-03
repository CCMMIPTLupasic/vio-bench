"""Test a GT-free window confidence signal by re-estimating translation on each half image."""

import argparse
import csv
from pathlib import Path
import cv2
import h5py
import numpy as np
from stereo_odometry import (
    geometry,
    imu_rates,
    gyro_between,
    temporal,
    match_sparse,
    fixed_rotation,
)
from joint_stereo import refine
from anchor_replay import interpolate, readanchors
from window_scores import load_truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "anchors", "gt", "out"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    cv2.setNumThreads(2)
    wins = readanchors(a.anchors)
    trace = np.genfromtxt(str(a.anchors) + ".trace.csv", delimiter=",", names=True)
    biases = {round(t, 6): b for t, b in zip(trace["t_s"], trace["bias_px"])}
    diagnostics = []
    with h5py.File(a.data) as f:
        K, B, P, mp = geometry(f)
        fb = K[0, 0] * B
        it, w = imu_rates(f, P)
        ts = f["ovc/ts"][:] * 1e-6
        T_P_I = f["ovc/imu/calib/T_to_prophesee_left"][:]

        def im(i, side):
            src = f["ovc/" + ("left", "right")[side] + "/data"][i].squeeze()
            return cv2.remap(src, *mp[side], cv2.INTER_LINEAR)

        for win in wins:
            a0 = int(np.argmin(abs(ts - win.start)))
            last = int(np.argmin(abs(ts - win.end)))
            left = im(a0, 0)
            right = im(a0, 1)
            disagreements = []
            for i in range(a0, last, 3):
                j = i + 3
                next_l = im(j, 0)
                next_r = im(j, 1)
                bias = biases[round(ts[i], 6)]
                p, q = temporal(left, next_l, selection="grid")
                d = match_sparse(left, right, p)
                d1 = match_sparse(next_l, next_r, np.rint(q))
                R = gyro_between(ts[i], ts[j], it, w)
                halves = []
                for side in (p[:, 0] < left.shape[1] / 2, p[:, 0] >= left.shape[1] / 2):
                    T, _ = fixed_rotation(
                        p[side], q[side], d[side], K, fb, R, bias=bias
                    )
                    T, _ = refine(
                        p[side], q[side], d[side], d1[side], K, fb, R, T, bias=bias
                    )
                    if T is not None:
                        halves.append(T[:3, 3])
                if len(halves) == 2:
                    l, r = halves
                    mean = 0.5 * (np.linalg.norm(l) + np.linalg.norm(r))
                    if mean > 0.10:
                        disagreements.append(np.linalg.norm(l - r) / mean)
                left, right = next_l, next_r
            v = np.median(disagreements) if disagreements else np.nan
            diagnostics.append(
                [
                    win.start,
                    win.end,
                    win.metres,
                    len(disagreements),
                    v,
                    len(disagreements) >= 8 and v <= 0.12,
                ]
            )
    # GT only labels estimates and frozen accept/reject decisions.
    gt, xyz = load_truth(a.gt, T_P_I)
    with a.out.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "start_s",
                "end_s",
                "measured_m",
                "paired_steps",
                "disagreement",
                "accept",
                "gt_m",
            ]
        )
        for row in diagnostics:
            x, y = row[:2]
            if x < gt[0] or y > gt[-1]:
                continue
            chord = np.linalg.norm(np.diff(interpolate(gt, xyz, [x, y]), axis=0)[0])
            writer.writerow([*row, chord])


if __name__ == "__main__":
    main()
