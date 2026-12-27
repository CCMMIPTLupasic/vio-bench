"""Build a portable frozen map from metric poses and selected synchronized frames."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from tools.route_map.features import match
from tools.route_map.localizer import root
from tools.route_map.mapper import frames_to_camera
from tools.route_map.reconstruct import landmark_map, multiview


def encode(gray, rho, step=1):
    """rho is inverse optical depth (1/m), zero means unknown."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Grayscale uint8 required")
    if rho.shape != gray[::step, ::step].shape:
        raise ValueError("Depth grid not aligned with image")
    orb = cv2.ORB_create(
        nfeatures=850, scaleFactor=1.2, nlevels=6, edgeThreshold=18, fastThreshold=9
    )
    _, o = orb.detectAndCompute(gray, None)
    if o is None:
        o = np.empty((0, 32), "B")
    k, d = cv2.SIFT_create(nfeatures=1150, contrastThreshold=0.015).detectAndCompute(
        gray, None
    )
    if not k:
        return o, np.empty((0, 3), "f"), np.empty((0, 128), "B")
    u = np.float32([q.pt for q in k])
    ix = np.rint(u / step).astype(int).clip(0, np.array(rho.shape[::-1]) - 1)
    z = rho[ix[:, 1], ix[:, 0]]
    return o, np.c_[u, np.where(np.isfinite(z) & (z > 0), z, 0)], d.astype("B")


def make_map(path, K, T, poses, ids, features, workers=1):
    """poses contains time, xyz and xyzw of the IMU. T maps camera vectors to IMU axes."""
    if len(poses) < 3 or len(poses) != len(ids) or len(features) != len(ids):
        raise ValueError("Need matching keyframes, timestamps and features")
    if not np.all(np.isfinite(poses)) or not np.all(np.diff(poses[:, 0]) > 0):
        raise ValueError("Non-monotone or missing poses")
    R, C = frames_to_camera(poses, T)
    orb, uv, d = zip(*features)
    v = [root(x) for x in d]
    pairs = [
        (i, j)
        for i in range(len(C))
        for j in range(i + 1, min(len(C), i + 14))
        if np.linalg.norm(C[i] - C[j]) > 0.10
    ]

    def match_pair(pair):
        i, j = pair
        return match(v[i], v[j])

    with ThreadPoolExecutor(workers) as pool:
        edges = dict(zip(pairs, pool.map(match_pair, pairs)))
    depth = multiview(uv, K, R, C, edges)
    xyz, _, labels = landmark_map(uv, K, R, C, depth, "mix")
    if not np.any(np.concatenate(labels)):
        raise ValueError("No valid 3D points in map")
    np.savez_compressed(
        path,
        K=K,
        T=T,
        pos=C,
        xyz=np.vstack(xyz),
        sift=np.vstack(d),
        cuts=np.cumsum([0] + list(map(len, d))),
        orb=np.vstack(orb),
        orb_cuts=np.cumsum([0] + list(map(len, orb))),
        uv=np.vstack(uv)[:, :2],
        times=poses[:, 0],
        ids=ids,
    )
    return dict(
        observations=int(sum(np.concatenate(labels) > 0)),
        triangulated=int(sum(np.concatenate(labels) == 2)),
    )
