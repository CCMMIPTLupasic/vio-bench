"""Measure metric relative poses on the public M3ED OVC stereo pair, without GT.

Input is the original data.h5 or a sparse mirror with the same layout.
Each output transform maps camera i+1 coordinates to camera i. Times are seconds.
"""

import argparse
from pathlib import Path
import time
import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from stereo_rect import maps, rect_geometry
from joint_stereo import DisparityCalibrator, refine

METHODS = (
    "dense_corrected",
    "dense_raw",
    "sparse_corrected",
    "sparse_raw",
    "dense_gyro",
    "sparse_gyro",
    "dense_fixed",
    "sparse_fixed",
    "dense_joint",
    "sparse_joint",
    "dense_autocal",
    "sparse_autocal",
    "dense_shrink",
    "sparse_shrink",
)
LK = dict(winSize=(21, 21), maxLevel=3, criteria=(3, 30, 0.01))


def geometry(data):
    cal = {}
    for index, side in enumerate(("left", "right")):
        g = data[f"ovc/{side}/calib"]
        name = f"cam{index}"
        cal[name] = dict(
            intrinsics=g["intrinsics"][:],
            distortion=g["distortion_coeffs"][:],
            distortion_model=g["distortion_model"][()].decode(),
            resolution=g["resolution"][:],
        )
        cal["T_imu_" + name] = g["T_to_prophesee_left"][:]
    # rect_geometry composes poses in the common frame passed in (Prophesee-left).
    geom = rect_geometry(cal)
    K = np.array(
        [[geom["fx"], 0, geom["cx"]], [0, geom["fy"], geom["cy"]], [0, 0, 1.0]]
    )
    remap = [
        maps(cal[f"cam{i}"], geom[f"R{i}"], K, (geom["width"], geom["height"]))
        for i in range(2)
    ]
    return K, geom["baseline"], geom["T_imu_rect"], remap


def match_sparse(left, right, points):
    """Rectified epipolar ZNCC, uniqueness test, subpixel peak interpolation."""
    radius, maxdisp = 5, 96
    ds = np.full(len(points), np.nan)
    for i, (u, v) in enumerate(points.astype(int)):
        lo = max(radius, u - maxdisp)
        if (
            u - lo < 4
            or v < radius
            or v + radius >= left.shape[0]
            or u + radius >= left.shape[1]
        ):
            continue
        tpl = left[v - radius : v + radius + 1, u - radius : u + radius + 1]
        strip = right[v - radius : v + radius + 1, lo - radius : u + radius + 1]
        score = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)[0]
        j = int(score.argmax())
        if j == 0 or j + 1 == len(score) or score[j] < 0.82:
            continue
        runnerup = max(
            score[: max(0, j - 2)].max(initial=-1), score[j + 3 :].max(initial=-1)
        )
        if score[j] - runnerup < 0.06:
            continue
        a, b, c = map(float, score[j - 1 : j + 2])
        frac = (
            np.clip(0.5 * (a - c) / (a - 2 * b + c), -0.5, 0.5)
            if a - 2 * b + c < -1e-6
            else 0.0
        )
        ds[i] = u - (lo + j + frac)
    return ds


def temporal(a, b, bridge=(), selection="global", disparity=None, max_corners=600):
    # Per-tile contrast thresholds keep darker, low-contrast ground regions
    # represented even when there are high-contrast treetops in the image.
    mask = np.zeros_like(a)
    mask[12:-12, 12:-12] = 255
    if selection == "global":
        p = cv2.goodFeaturesToTrack(a, max_corners, 0.009, 7, mask=mask, blockSize=5)
    else:
        if selection == "depth-grid":
            if disparity is None:
                raise ValueError("depth-grid needs a disparity map")
            mask[(disparity < 2.5) | (disparity > 80)] = 0
        pts = []
        tile_budget = max(
            1, max_corners // (((a.shape[0] + 79) // 80) * ((a.shape[1] + 79) // 80))
        )
        for y in range(0, a.shape[0], 80):
            for x in range(0, a.shape[1], 80):
                tile = a[y : y + 80, x : x + 80]
                local = cv2.goodFeaturesToTrack(
                    tile,
                    tile_budget,
                    0.009,
                    7,
                    mask=mask[y : y + 80, x : x + 80],
                    blockSize=5,
                )
                if local is not None:
                    pts.append(local + np.float32([x, y]))
        p = np.concatenate(pts) if pts else None
    if p is None:
        return np.empty((0, 2), "f"), np.empty((0, 2), "f")
    tracked = p.copy()
    prev = a
    for img in (*bridge, b):
        if len(p) == 0:
            break
        q, s, _ = cv2.calcOpticalFlowPyrLK(prev, img, tracked, None, **LK)
        back, r, _ = cv2.calcOpticalFlowPyrLK(img, prev, q, None, **LK)
        ok = (
            (s.ravel() > 0)
            & (r.ravel() > 0)
            & (np.linalg.norm(back[:, 0] - tracked[:, 0], axis=1) < 0.5)
        )
        ok &= ((q[:, 0] > 4) & (q[:, 0] < np.array([a.shape[1], a.shape[0]]) - 5)).all(
            axis=1
        )
        p, tracked = p[ok], q[ok]
        prev = img
    return p[:, 0], tracked[:, 0]


def points3d(p, d, K, fB):
    rays = np.column_stack(
        ((p[:, 0] - K[0, 2]) / K[0, 0], (p[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(p)))
    )
    return rays * (fB / d[:, None])


def relative_pose(p, q, d, offset, K, fB, gyro_R=None):
    finite = np.isfinite(d) & (d > 2) & (d < 96)
    if finite.sum() < 10:
        return None, 0
    X = points3d(p[finite], d[finite] + offset, K, fB)
    uv = q[finite].astype(float)
    cv2.setRNGSeed(123)
    ok, rv, t, ins = cv2.solvePnPRansac(
        X,
        uv,
        K,
        None,
        iterationsCount=90,
        reprojectionError=1.5,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or ins is None or len(ins) < 10:
        return None, 0
    ix = ins[:, 0]
    rv, t = cv2.solvePnPRefineLM(X[ix], uv[ix], K, None, rv, t)
    R = cv2.Rodrigues(rv)[0]
    if gyro_R is not None:
        # Use visual consensus for initialization, gyro rotation for reprojection.
        R = gyro_R
        Xr = X @ R.T
        n = (uv - K[:2, 2]) / np.array([K[0, 0], K[1, 1]])
        A = np.zeros((len(n), 2, 3))
        A[:, 0, 0] = 1
        A[:, 1, 1] = 1
        A[:, :, 2] = -n
        b = n * Xr[:, 2:3] - Xr[:, :2]
        for _ in range(4):
            z = (Xr[:, 2] + float(t[2, 0])).clip(0.2)
            res = (A @ t).reshape(-1, 2) - b
            pixel_norm = K[0, 0] * np.linalg.norm(res, axis=1) / z
            weights = np.minimum(1, 1.0 / pixel_norm.clip(0.01)) / z**2
            weights[pixel_norm > 5] = 0
            if (weights > 0).sum() < 10:
                return None, 0
            w = np.sqrt(weights)
            t = np.linalg.lstsq(
                (A * w[:, None, None]).reshape(-1, 3),
                (b * w[:, None]).ravel(),
                rcond=None,
            )[0][:, None]
    T = np.eye(4)
    T[:3, :3] = R.T
    T[:3, 3] = (-R.T @ t).ravel()
    return T, len(ix)


def fixed_rotation(p, q, d, K, fB, R, bias=1.5):
    """Two-point translation hypotheses with known rotation and metric stereo depths."""
    valid = np.isfinite(d) & (d > 2) & (d < 96) & (d + bias > 1.0)
    if valid.sum() < 8 or R is None:
        return None, 0
    X = points3d(p[valid], d[valid] + bias, K, fB) @ R.T
    rays = (q[valid] - K[:2, 2]) / K[0, 0]
    A = np.zeros((len(X), 2, 3))
    A[:, 0, 0] = 1
    A[:, 1, 1] = 1
    A[:, :, 2] = -rays
    y = rays * X[:, 2:] - X[:, :2]
    rng = np.random.default_rng(123)
    pairs = rng.integers(0, len(X), size=(96, 2))
    Ap = A[pairs].reshape(-1, 4, 3)
    yp = y[pairs].reshape(-1, 4, 1)
    trans = np.linalg.pinv(Ap) @ yp
    # Each sample is equally weighted during robust consensus.
    z = X[None, :, 2] + trans[:, 2, :]
    residual = (
        np.linalg.norm(np.einsum("nij,kj->kni", A, trans[:, :, 0]) - y, axis=2)
        * K[0, 0]
        / np.maximum(z, 0.1)
    )
    loss = np.minimum(residual, 2.0).sum(1)
    t = trans[np.argmin(loss)].reshape(3)
    for _ in range(4):
        z = np.maximum(0.1, X[:, 2] + t[2])
        error = np.linalg.norm(A @ t - y, axis=1) * K[0, 0] / z
        good = error < 3
        if good.sum() < 8:
            return None, 0
        weights = np.sqrt(np.minimum(1, 0.8 / error.clip(0.01))) * good / z
        t = np.linalg.lstsq(
            (A * weights[:, None, None]).reshape(-1, 3),
            (y * weights[:, None]).ravel(),
            rcond=None,
        )[0]
    T = np.eye(4)
    T[:3, :3] = R.T
    T[:3, 3] = -R.T @ t
    return T, int(good.sum())


def imu_rates(data, T_P_C):
    t = data["ovc/imu/ts"][:].astype(float) * 1e-6
    w = data["ovc/imu/omega"][:]
    valid = np.isfinite(w).all(1) & (t > -1) & (t < 1 + data["ovc/ts"][-1] * 1e-6)
    t, ix = np.unique(t[valid], return_index=True)
    R_C_I = T_P_C[:3, :3].T @ data["ovc/imu/calib/T_to_prophesee_left"][:3, :3]
    return t, w[valid][ix] @ R_C_I.T


def gyro_between(t0, t1, ts, w):
    inner = ts[
        np.searchsorted(ts, t0, side="right") : np.searchsorted(ts, t1, side="left")
    ]
    grid = np.r_[t0, inner, t1]
    if np.max(np.diff(grid)) > 0.025:
        return None
    # Left-hold uses only samples already available at the start of each
    # subinterval, including the final fraction before the camera timestamp.
    ids = np.searchsorted(ts, grid[:-1], side="right") - 1
    if np.any(ids < 0) or np.any(grid[1:] - ts[ids] > 0.025):
        return None
    rate = w[ids]
    body = np.eye(3)
    for Ri in Rotation.from_rotvec(rate * np.diff(grid)[:, None]).as_matrix():
        body = body @ Ri
    return body.T


def run(path, out, stride, first, last, infill=None, selection="global"):
    cv2.setNumThreads(2)
    stereo = cv2.StereoSGBM_create(
        0, 128, 5, 200, 800, 1, 31, 10, 100, 2, cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )
    from contextlib import ExitStack

    with ExitStack() as stack:
        data = stack.enter_context(h5py.File(path, "r"))
        inter = stack.enter_context(h5py.File(infill, "r")) if infill else None
        K, B, T_P_C, mp = geometry(data)
        its, omega = imu_rates(data, T_P_C)
        stamps = data["ovc/ts"][:] * 1e-6
        indices = np.arange(first, min(len(stamps), last), stride)
        if "have" in data and not np.all(data["have"][:, indices]):
            raise ValueError("Missing input image(s)")

        def get(side, i, source=None):
            img = (data if source is None else source)[
                "ovc/" + ("left", "right")[side] + "/data"
            ][i].squeeze()
            return cv2.remap(img, *mp[side], cv2.INTER_LINEAR)

        T = np.full((len(indices) - 1, len(METHODS), 4, 4), np.nan)
        counts = np.zeros(T.shape[:2], int)
        cost = np.zeros((len(T), 5))
        gyro_rot = np.full((len(T), 3, 3), np.nan)
        bias_stats = np.full((len(T), 2, 6), np.nan)
        calibrators = [DisparityCalibrator(), DisparityCalibrator()]
        biases = np.full((len(T), 2), np.nan)
        track_stats = np.full((len(T), 6), np.nan)
        a = get(0, indices[0])
        right = get(1, indices[0])
        disp = stereo.compute(a, right).astype("f") / 16
        for k, (i, j) in enumerate(zip(indices, indices[1:])):
            start = time.perf_counter()
            b = get(0, j)
            next_right = get(1, j)
            bridge = []
            if inter is not None:
                if "have" in inter and not inter["have"][0, i + 1 : j].all():
                    raise ValueError(f"Missing native image in {i}:{j}")
                bridge = [get(0, n, inter) for n in range(i + 1, j)]

            def elapsed(col):
                nonlocal start
                end = time.perf_counter()
                cost[k, col] = end - start
                start = end

            elapsed(0)
            p, q = temporal(a, b, bridge, selection, disp)
            elapsed(1)
            next_disp = stereo.compute(b, next_right).astype("f") / 16
            u, v = p.astype(int).T
            dense = disp[v, u]
            qu, qv = np.rint(q).astype(int).T
            target_dense = next_disp[qv, qu]
            elapsed(2)
            sparse = match_sparse(a, right, p)
            target_sparse = match_sparse(b, next_right, np.rint(q))
            elapsed(3)
            ds_ok = np.isfinite(sparse) & (sparse > 2) & (sparse < 96)
            dg_ok = np.isfinite(dense) & (dense > 2) & (dense < 96)
            track_stats[k] = [
                len(p),
                dg_ok.sum(),
                ds_ok.sum(),
                np.median(dense[dg_ok]) if dg_ok.any() else np.nan,
                np.median(sparse[ds_ok]) if ds_ok.any() else np.nan,
                np.mean(p[:, 1] > 0.55 * a.shape[0]) if len(p) else np.nan,
            ]
            R = gyro_between(stamps[i], stamps[j], its, omega)
            if R is not None:
                gyro_rot[k] = R.T
            for m, (d, bias, rot) in enumerate(
                (
                    (dense, 1.5, None),
                    (dense, 0, None),
                    (sparse, 1.5, None),
                    (sparse, 0, None),
                    (dense, 1.5, R),
                    (sparse, 1.5, R),
                )
            ):
                if m >= 4 and rot is None:
                    continue
                result, counts[k, m] = relative_pose(p, q, d, bias, K, K[0, 0] * B, rot)
                if result is not None:
                    T[k, m] = result
            for m, d in ((6, dense), (7, sparse)):
                result, counts[k, m] = fixed_rotation(p, q, d, K, K[0, 0] * B, R)
                if result is not None:
                    T[k, m] = result
                target = target_dense if m == 6 else target_sparse
                joint, njoint = refine(
                    p,
                    q,
                    d,
                    target,
                    K,
                    K[0, 0] * B,
                    R,
                    result,
                    stats=bias_stats[k, m - 6],
                )
                if joint is not None:
                    T[k, m + 2] = joint
                    counts[k, m + 2] = njoint
                calibrator = calibrators[m - 6]
                bias = calibrator.bias()
                biases[k, m - 6] = bias
                adjusted, n = (
                    refine(p, q, d, target, K, K[0, 0] * B, R, result, bias=bias)
                    if bias != 1.5
                    else (joint, njoint)
                )
                if adjusted is not None:
                    T[k, m + 4] = adjusted
                    counts[k, m + 4] = n
                # Equal-weight shrinkage toward the prior calibration. This
                # setting was chosen on the first 30 s and then frozen.
                half, n = (
                    refine(
                        p,
                        q,
                        d,
                        target,
                        K,
                        K[0, 0] * B,
                        R,
                        result,
                        bias=(1.5 + bias) / 2,
                    )
                    if bias != 1.5
                    else (joint, njoint)
                )
                if half is not None:
                    T[k, m + 6] = half
                    counts[k, m + 6] = n
                calibrator.observe(bias_stats[k, m - 6])
            elapsed(4)
            a, right, disp = b, next_right, next_disp
            if k % 100 == 0:
                print(k, counts[k], flush=True)
        np.savez_compressed(
            out,
            stamps=stamps[indices],
            T=T,
            counts=counts,
            methods=METHODS,
            cost=cost,
            T_P_C=T_P_C,
            T_C_I=np.linalg.inv(T_P_C) @ data["ovc/imu/calib/T_to_prophesee_left"][:],
            gyro_rot=gyro_rot,
            bias_stats=bias_stats,
            biases=biases,
            track_stats=track_stats,
            K=K,
            baseline=B,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=10**8)
    ap.add_argument(
        "--infill", help="native-rate intermediate left frames in M3ED HDF5 format"
    )
    ap.add_argument(
        "--points", choices=["global", "grid", "depth-grid"], default="global"
    )
    args = ap.parse_args()
    run(
        args.data,
        args.out,
        args.stride,
        args.first,
        args.last,
        args.infill,
        args.points,
    )
