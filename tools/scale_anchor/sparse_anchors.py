"""Emit sparse binocular metric translation windows directly from M3ED HDF5.

No accelerometer, dense depth, model or ground truth. With --every 5 the
estimator processes the 1.8 s capture burst once every 9 s. The gyro and
stereo frames up to the last image are sufficient to emit each anchor.
"""

import argparse
from contextlib import ExitStack
import csv
import time
import cv2
import h5py
import numpy as np
from joint_stereo import DisparityCalibrator, refine
from stereo_odometry import (
    geometry,
    imu_rates,
    gyro_between,
    temporal,
    match_sparse,
    fixed_rotation,
)


def run(
    data_path,
    out,
    every=1,
    infill=None,
    shrink=0.5,
    window=15,
    stored_bursts=False,
    corners=600,
    nominal=1.5,
    start_step=0,
):
    if (
        every < 1
        or window < 1
        or start_step < 0
        or (stored_bursts and start_step)
        or not 0 <= shrink <= 1
    ):
        raise ValueError("Invalid schedule")
    cv2.setNumThreads(2)
    wall = time.perf_counter()
    hot = []
    records = []
    trace = []
    frame_cost = []
    history = DisparityCalibrator(nominal)
    with ExitStack() as stack:
        data = stack.enter_context(h5py.File(data_path))
        inter = stack.enter_context(h5py.File(infill)) if infill else None
        K, B, P, mp = geometry(data)
        fb = K[0, 0] * B
        C_I = np.linalg.inv(P) @ data["ovc/imu/calib/T_to_prophesee_left"][:]
        imu_t, gyro = imu_rates(data, P)
        st = data["ovc/ts"][:] * 1e-6

        def image(i, side, h=data):
            if "have" in h and not h["have"][side, i]:
                raise ValueError(f"Missing capture {i} {side}")
            source = h["ovc/" + ("left", "right")[side] + "/data"][i].squeeze()
            return cv2.remap(source, *mp[side], cv2.INTER_LINEAR)

        starts = (
            data["starts"][:][::every]
            if stored_bursts
            else range(3 * start_step, len(st) - 3 * window, 3 * window * every)
        )
        for i0 in starts:
            i1 = i0 + 3 * window
            tick = time.perf_counter()
            left = image(i0, 0)
            right = image(i0, 1)
            pose = np.eye(4)
            usable = True
            inliers = []
            for i in range(i0, i1, 3):
                mark = time.perf_counter()
                b = image(i + 3, 0)
                rb = image(i + 3, 1)
                bridge = (
                    [image(i + k, 0, inter) for k in (1, 2)]
                    if inter is not None
                    else []
                )
                p, q = temporal(left, b, bridge, "grid", max_corners=corners)
                d = match_sparse(left, right, p)
                d1 = match_sparse(b, rb, np.rint(q))
                R = gyro_between(st[i], st[i + 3], imu_t, gyro)
                init, n = fixed_rotation(p, q, d, K, fb, R, bias=nominal)
                stats = np.full(6, np.nan)
                T, n = refine(p, q, d, d1, K, fb, R, init, stats, bias=nominal)
                bias = nominal + shrink * (history.bias() - nominal)
                if T is not None and abs(bias - nominal) > 1e-9:
                    T, n = refine(p, q, d, d1, K, fb, R, init, bias=bias)
                history.observe(stats)
                if T is None:
                    usable = False
                else:
                    pose = pose @ T
                inliers.append(n)
                trace.append((st[i], bias, n))
                left, right = b, rb
                frame_cost.append(time.perf_counter() - mark)
            duration = time.perf_counter() - tick
            hot.append(duration)
            if usable:
                chord = np.linalg.norm((pose @ C_I)[:3, 3] - C_I[:3, 3])
                records.append(
                    (
                        st[i0],
                        st[i1],
                        chord,
                        st[i1],
                        min(inliers),
                        np.median(inliers),
                        duration,
                    )
                )
    if not hot:
        raise ValueError("No complete input windows for this schedule")
    with open(out, "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "start_s",
                "end_s",
                "metric_chord_m",
                "available_s",
                "min_inliers",
                "median_inliers",
                "cpu_wall_s",
            ]
        )
        w.writerows(records)
    np.savetxt(
        str(out) + ".trace.csv",
        trace,
        delimiter=",",
        header="t_s,bias_px,inliers",
        comments="",
    )
    print(
        f"accepted {len(records)} / {len(hot)} windows; capture {st[-1] - st[0]:.3f}s; wall {time.perf_counter() - wall:.3f}s"
    )
    print(
        f"mean per processed step {1000 * np.mean(frame_cost):.2f} ms; p90 {1000 * np.percentile(frame_cost, 90):.2f} ms"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--infill", help="native M3ED left images between graph frames")
    ap.add_argument("--shrink", type=float, default=0.5)
    ap.add_argument("--window", type=int, default=15)
    ap.add_argument(
        "--stored-bursts",
        action="store_true",
        help="Use the predefined external validation burst starts from the HDF5",
    )
    ap.add_argument(
        "--corners",
        type=int,
        default=600,
        help="GFTT budget, divided equally between tiles",
    )
    ap.add_argument(
        "--nominal-bias",
        type=float,
        default=1.5,
        help="Calibrated disparity offset in pixels for this rig profile",
    )
    ap.add_argument(
        "--start-step", type=int, default=0, help="Phase offset in graph steps"
    )
    a = ap.parse_args()
    run(
        a.data,
        a.out,
        a.every,
        a.infill,
        a.shrink,
        a.window,
        a.stored_bursts,
        a.corners,
        a.nominal_bias,
        a.start_step,
    )
