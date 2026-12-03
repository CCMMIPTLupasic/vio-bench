"""Alternative donor: gyro-derotated road flow, stereo height/normal refresh at intervals.

The lower central field of view and near-horizontal road are vehicle assumptions.
A missing plane or a weak translation fit yields a missing measurement.
"""

import argparse
from collections import deque
import cv2
import h5py
import numpy as np
from stereo_odometry import (
    geometry,
    imu_rates,
    gyro_between,
    temporal,
    match_sparse,
    points3d,
    fixed_rotation,
)


def road_roi(p, shape):
    h, w = shape
    y = p[:, 1] / h
    width = 0.13 + 0.25 * np.clip((y - 0.55) / 0.45, 0, 1)
    return (y > 0.56) & (abs(p[:, 0] / w - 0.5) < width)


def plane(p, d, K, fb):
    good = np.isfinite(d) & (d > 2) & (d < 65)
    X = points3d(p[good], d[good] + 1.5, K, fb)
    if len(X) < 12:
        return None
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(X), (150, 3))
    a, b, c = X[idx[:, 0]], X[idx[:, 1]], X[idx[:, 2]]
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
    normals *= np.where(normals[:, 1:2] < 0, -1.0, 1.0)
    height = np.sum(normals * a, axis=1)
    allowed = (normals[:, 1] > np.cos(np.deg2rad(35))) & (height > 0.4) & (height < 4)
    if not allowed.any():
        return None
    normals, height = normals[allowed], height[allowed]
    err = np.abs(normals @ X.T - height[:, None])
    tol = 0.08 + 0.006 * X[:, 2]
    mask = err < tol
    best = int(np.argmax(mask.sum(1)))
    use = X[mask[best]]
    if (
        len(use) < 12
        or len(use) < 0.37 * len(X)
        or np.ptp(use[:, 0]) < 0.75
        or np.ptp(use[:, 2]) < 2
    ):
        return None
    center = use.mean(0)
    n = np.linalg.svd(use - center, full_matrices=False)[2][-1]
    if n[1] < 0:
        n = -n
    h = center @ n
    if n[1] < np.cos(np.deg2rad(35)) or not 0.4 < h < 4:
        return None
    return n, h, len(use)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data")
    ap.add_argument("output")
    ap.add_argument("--every", type=int, default=75)
    ap.add_argument("--last", type=int, default=10**7)
    a = ap.parse_args()
    cv2.setNumThreads(2)
    with h5py.File(a.data) as f:
        K, B, P, mp = geometry(f)
        fb = K[0, 0] * B
        its, gyro = imu_rates(f, P)
        st = f["ovc/ts"][:] * 1e-6
        idx = np.arange(0, min(a.last, len(st)), 3)
        steps = np.full((len(idx) - 1, 4, 4), np.nan)
        rots = np.full((len(steps), 3, 3), np.nan)
        log = []
        heights = deque(maxlen=8)
        n = None
        right_reads = 0

        def image(i, j):
            if "have" in f and not f["have"][j, i]:
                raise ValueError(f"Missing frame {i}")
            img = f["ovc/" + ("left", "right")[j] + "/data"][i].squeeze()
            return cv2.remap(img, *mp[j], cv2.INTER_LINEAR)

        left = image(idx[0], 0)
        for k, (i, j) in enumerate(zip(idx, idx[1:])):
            b = image(j, 0)
            p, q = temporal(left, b, selection="grid")
            road = road_roi(p, left.shape)
            p, q = p[road], q[road]
            if k % a.every == 0 or (n is None and k < 8):
                right = image(i, 1)
                right_reads += 1
                fitted = plane(p, match_sparse(left, right, p), K, fb)
                if fitted is not None:
                    n, h, size = fitted
                    heights.append(h)
            R = gyro_between(st[i], st[j], its, gyro)
            if R is not None:
                rots[k] = R.T
            count = 0
            if n is not None and R is not None:
                ray = np.column_stack(((p - K[:2, 2]) / K[0, 0], np.ones(len(p))))
                d = fb * (ray @ n) / np.median(heights)
                T, count = fixed_rotation(p, q, d, K, fb, R, bias=0.0)
                if T is not None:
                    steps[k] = T
                n = R @ n
            log.append(
                [st[i], len(p), count, np.median(heights) if heights else np.nan]
            )
            left = b
        np.savez_compressed(
            a.output,
            stamps=st[idx],
            T=steps,
            gyro_rot=rots,
            log=log,
            reads=right_reads,
            T_P_I=f["ovc/imu/calib/T_to_prophesee_left"][:],
            T_C_I=np.linalg.inv(P) @ f["ovc/imu/calib/T_to_prophesee_left"][:],
        )
        print(
            "right images",
            right_reads,
            "valid steps",
            np.isfinite(steps[:, 0, 0]).sum(),
            "/",
            len(steps),
        )


if __name__ == "__main__":
    main()
