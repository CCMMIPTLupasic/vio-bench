"""Reproduce the Tree Tunnel stereo scale experiment on a prepared sequence.

Inputs are a complete camera timestamp CSV (integer ns in column one), grayscale
rectified left/right PNG pairs named <ns>.png, gyro.csv (seconds, camera wx/wy/wz),
and intrinsics.yaml (K parameters, baseline_m, T_camera_output). Image-only windows
are computed without loading published poses, GNSS or GT. Durations are in seconds.
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from joint_stereo import DisparityCalibrator, refine
from stereo_odometry import fixed_rotation, gyro_between, match_sparse, temporal


def timestamps(path):
    with path.open() as stream:
        return np.array(
            [
                int(line.split(",")[0])
                for line in stream
                if line.strip() and line.lstrip()[0].isdigit()
            ],
            dtype=np.int64,
        )


def nearest(times, target):
    j = np.clip(np.searchsorted(times, target), 0, len(times) - 1)
    i = max(0, j - 1)
    return int(i if abs(times[i] - target) < abs(times[j] - target) else j)


def schedule(ns, period, phase, window=1.8):
    seconds = (ns - ns[0]) * 1e-9
    for target in np.arange(phase, seconds[-1] - window + 1e-9, period):
        left = nearest(seconds, target)
        right = nearest(seconds, target + window)
        if right > left:
            yield left, right


def measure(
    inputs, grid, period, phase, corners, output, window=1.8, *, observe_step=None
):
    ns = timestamps(grid)
    if np.any(np.diff(ns) <= 0):
        raise ValueError("Camera times must increase")
    sensor = yaml.safe_load((inputs / "intrinsics.yaml").read_text())
    K = np.array(
        [[sensor["fx"], 0, sensor["cx"]], [0, sensor["fy"], sensor["cy"]], [0, 0, 1.0]],
        float,
    )
    fb = sensor["fx"] * sensor["baseline_m"]
    cam_from_output = np.array(sensor["T_camera_output"], float)
    if (
        cam_from_output.shape != (4, 4)
        or fb <= 0
        or not np.isclose(K[0, 0], K[1, 1], rtol=0.01)
    ):
        raise ValueError("Unsupported rectified rig")
    gyro = np.genfromtxt(inputs / "gyro.csv", delimiter=",", comments="#", ndmin=2)
    gyro = gyro[np.isfinite(gyro).all(1)]
    if gyro.shape[1] != 4 or len(gyro) < 2 or np.any(np.diff(gyro[:, 0]) <= 0):
        raise ValueError("Expected strictly ordered camera-frame angular rates")
    ts = ns.astype(float) * 1e-9
    cv2.setNumThreads(2)
    # Zero for the calibrated rectified rigs. Tree Tunnel's +1.5 px was rig-specific.
    nominal = 0.0
    history = DisparityCalibrator(nominal)
    rows = []

    def images(i):
        files = [inputs / side / f"{ns[i]}.png" for side in ("left", "right")]
        pair = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in files]
        if any(im is None for im in pair) or pair[0].shape != pair[1].shape:
            raise OSError(f"Missing stereo pair or inconsistent raster: {files}")
        return pair

    for a, b in schedule(ns, period, phase, window):
        start = time.perf_counter()
        left, right = images(a)
        pose = np.eye(4)
        counts = []
        usable = True
        missing_gyro = 0
        for i in range(a, b):
            step_start = time.perf_counter() if observe_step else None
            nxt, nxt_right = images(i + 1)
            p, q = temporal(left, nxt, selection="grid", max_corners=corners)
            d = match_sparse(left, right, p)
            d1 = match_sparse(nxt, nxt_right, np.rint(q))
            R = gyro_between(ts[i], ts[i + 1], gyro[:, 0], gyro[:, 1:])
            init, _ = fixed_rotation(p, q, d, K, fb, R, bias=nominal)
            stats = np.full(6, np.nan)
            motion, n = refine(p, q, d, d1, K, fb, R, init, stats, bias=nominal)
            bias = nominal + 0.5 * (history.bias() - nominal)
            if motion is not None and abs(bias - nominal) > 1e-9:
                motion, n = refine(p, q, d, d1, K, fb, R, init, bias=bias)
            history.observe(stats)
            if observe_step:
                stereo_matches = int(np.count_nonzero((d > 2) & (d < 96)))
                observe_step(
                    i,
                    motion,
                    time.perf_counter() - step_start,
                    len(p),
                    stereo_matches,
                    R is not None,
                    init is not None,
                    n,
                )
            if motion is None:
                usable = False
            else:
                pose = pose @ motion
            missing_gyro += R is None
            counts.append(n)
            left, right = nxt, nxt_right
        chord = np.linalg.norm((pose @ cam_from_output)[:3, 3] - cam_from_output[:3, 3])
        rows.append(
            [
                ts[a],
                ts[b],
                chord if usable else "",
                ts[b],
                time.perf_counter() - start,
                len(counts),
                min(counts),
                missing_gyro,
            ]
        )
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "start_s",
                "end_s",
                "metric_chord_m",
                "available_s",
                "cpu_wall_s",
                "steps",
                "min_inliers",
                "steps_without_gyro",
            ]
        )
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "grid", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--period", type=float, default=9.0)
    parser.add_argument("--window", type=float, default=1.8)
    parser.add_argument("--phase", type=float, default=0.0)
    parser.add_argument("--corners", type=int, default=240)
    arg = parser.parse_args()
    measure(
        arg.inputs, arg.grid, arg.period, arg.phase, arg.corners, arg.output, arg.window
    )
