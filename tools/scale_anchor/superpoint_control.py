"""Independent SP100 native-LK control using metric landmarks at birth and rolling PnP, without BA."""

import argparse
import importlib.util
import time
from pathlib import Path
import cv2
import h5py
import numpy as np
from scipy.spatial import cKDTree
from stereo_odometry import geometry, gyro_between, imu_rates, points3d


def balanced(corners, width, height):
    # Deterministic round-robin over cells in confidence order, capped at 100.
    cells = {}
    for x, y, score in corners.T:
        if x < 8 or y < 8 or x >= width - 8 or y >= height - 8:
            continue
        key = (int(y) // 80, int(x) // 80)
        cells.setdefault(key, []).append((score, x, y))
    ordered = []
    for rank in range(max(map(len, cells.values()), default=0)):
        layer = sorted((v[rank] for v in cells.values() if rank < len(v)), reverse=True)
        ordered.extend((x, y) for _, x, y in layer)
        if len(ordered) >= 100:
            break
    return np.asarray(ordered[:100], np.float32).reshape(-1, 2)


def track(points, images):
    ids = np.arange(len(points))
    current = points.reshape(-1, 1, 2)
    opts = dict(winSize=(17, 17), maxLevel=3, criteria=(3, 30, 0.01))
    for a, b in zip(images, images[1:]):
        if not len(ids):
            break
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, current, None, **opts)
        back, rev, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None, **opts)
        valid = (
            (ok[:, 0] > 0)
            & (rev[:, 0] > 0)
            & (np.linalg.norm(back[:, 0] - current[:, 0], axis=1) < 0.35)
        )
        valid &= (
            (nxt[:, 0] > 5) & (nxt[:, 0] < np.array([b.shape[1], b.shape[0]]) - 6)
        ).all(1)
        current = nxt[valid]
        ids = ids[valid]
    return ids, current[:, 0]


def solve(X, uv, K):
    if len(X) < 10:
        return None, 0
    cv2.setRNGSeed(77)
    valid, r, t, ix = cv2.solvePnPRansac(
        X,
        uv.astype(float),
        K,
        None,
        iterationsCount=100,
        reprojectionError=1.5,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not valid or ix is None or len(ix) < 10:
        return None, 0
    j = ix[:, 0]
    r, t = cv2.solvePnPRefineLM(X[j], uv[j].astype(float), K, None, r, t)
    R = cv2.Rodrigues(r)[0]
    d = np.eye(4)
    d[:3, :3] = R.T
    d[:3, 3] = (-R.T @ t).ravel()
    return d, len(j)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("graph", "infill", "superpoint", "out"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--last", type=int, default=10**8)
    args = ap.parse_args()
    import torch

    torch.set_num_threads(5)
    cv2.setNumThreads(2)
    module = importlib.util.spec_from_file_location(
        "original_sp", args.superpoint / "demo_superpoint.py"
    )
    sp = importlib.util.module_from_spec(module)
    module.loader.exec_module(sp)
    model = sp.SuperPointFrontend(
        str(args.superpoint / "superpoint_v1.pth"), 4, 0.015, 0.7, cuda=False
    )
    stereo = cv2.StereoSGBM_create(
        0, 128, 5, 200, 800, 1, 31, 10, 100, 2, cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )
    with (
        h5py.File(args.graph) as data,
        h5py.File(args.infill) as infill,
        torch.inference_mode(),
    ):
        K, B, P, maps = geometry(data)
        fb = K[0, 0] * B
        it, w = imu_rates(data, P)
        ts = data["ovc/ts"][:] * 1e-6
        frames = np.arange(0, min(len(ts), args.last), 3)

        def image(i, side=0, src=data):
            img = src["ovc/" + ("left", "right")[side] + "/data"][i].squeeze()
            return cv2.remap(img, *maps[side], cv2.INTER_LINEAR)

        left = image(0)
        world = np.empty((0, 3))
        live = np.empty((0, 2), "f")
        born = np.empty(0, int)
        pose = np.eye(4)
        velocity = np.zeros(3)
        steps = np.full((len(frames) - 1, 1, 4, 4), np.nan)
        gyro = np.full((len(steps), 3, 3), np.nan)
        counts = []
        wall = time.perf_counter()
        for k, (i, j) in enumerate(zip(frames, frames[1:])):
            # Four graph steps maximum age. Landmarks retain their birth stereo
            # geometry and need no repeated target depth measurement.
            kept = born >= k - 3
            world, live, born = world[kept], live[kept], born[kept]
            corners, _, _ = model.run(left.astype("f") / 255.0)
            new = balanced(corners, left.shape[1], left.shape[0])
            if len(live) and len(new):
                new = new[cKDTree(live).query(new)[0] > 3.0]
            raw = stereo.compute(left, image(i, 1)).astype("f") / 16
            x, y = np.rint(new).astype(int).T
            d = raw[y, x]
            ok = (d > 2) & (d < 96)
            new, d = new[ok], d[ok]
            X = points3d(new, d + 1.5, K, fb) @ pose[:3, :3].T + pose[:3, 3]
            world = np.vstack((world, X))
            live = np.vstack((live, new))
            born = np.r_[born, np.full(len(new), k)]
            mid = [image(i + s, src=infill) for s in [1, 2]]
            next_l = image(j)
            ids, q = track(live, [left, *mid, next_l])
            world, live, born = world[ids], q, born[ids]
            # Current local coordinates improve conditioning on a long trajectory.
            local = (world - pose[:3, 3]) @ pose[:3, :3]
            rel, n = solve(local, q, K)
            rg = gyro_between(ts[i], ts[j], it, w)
            if rg is not None:
                gyro[k] = rg.T
            if rel is not None:
                steps[k, 0] = rel
                velocity = pose[:3, :3] @ rel[:3, 3]
                pose = pose @ rel
            else:
                pose[:3, 3] += velocity
                if rg is not None:
                    pose[:3, :3] = pose[:3, :3] @ rg.T
            counts.append((len(corners.T), len(new), len(live), n))
            left = next_l
            if k % 100 == 0:
                print(k, counts[-1], round(time.perf_counter() - wall, 2), flush=True)
        np.savez_compressed(
            args.out,
            T=steps,
            gyro_rot=gyro,
            stamps=ts[frames],
            methods=["sp100_landmarks"],
            T_P_C=P,
            T_C_I=np.linalg.inv(P) @ data["ovc/imu/calib/T_to_prophesee_left"][:],
            counts=counts,
            wall=time.perf_counter() - wall,
        )


if __name__ == "__main__":
    main()
