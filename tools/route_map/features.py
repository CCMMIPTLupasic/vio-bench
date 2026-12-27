"""Generate reproducible image-only matching caches. No pose of a query enters matching."""

import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import cv2
import numpy as np
from tools.route_map.mapper import frames_to_camera
from tools.route_map.run import inputs


def sift(name):
    z = np.load(name + "_sift.npz")
    d = z["des"].astype("f")
    d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1))
    return np.split(z["rows"], z["cuts"][1:-1]), np.split(d, z["cuts"][1:-1])


def match(a, b):
    if len(b) < 2 or not len(a):
        return np.empty((0, 4), "f")
    x = cv2.BFMatcher(cv2.NORM_L2).knnMatch(a, b, k=2)
    return np.array(
        [
            (m.queryIdx, m.trainIdx, m.distance, m.distance / max(1e-8, n.distance))
            for m, n in x
            if m.distance < n.distance * 0.90 and m.distance < 0.62
        ],
        dtype="f",
    ).reshape(-1, 4)


def build(name):
    cv2.setNumThreads(1)
    K, T, tr, ts, idx, xy, des = inputs(name)
    m = np.sum(idx < 0.4 * len(tr))
    start = perf_counter()
    _, centers = frames_to_camera(tr[idx[:m]], T)
    uv, d = sift(name)
    edges = []
    for i in range(m):
        for j in range(i + 1, min(m, i + 14)):
            if np.linalg.norm(centers[i] - centers[j]) > 0.10:
                edges.append((i, j))

    def pair(ij):
        i, j = ij
        t = perf_counter()
        q = match(d[i], d[j])
        return q, perf_counter() - t

    with ThreadPoolExecutor(3) as pool:
        a, times = zip(*pool.map(pair, edges))
    print(
        name,
        len(edges),
        round(perf_counter() - start, 2),
        np.percentile(times, [50, 95]),
        flush=True,
    )
    np.savez(
        name + "_edges.npz",
        m=m,
        edges=edges,
        cuts=np.cumsum([0] + list(map(len, a))),
        pairs=np.vstack(a),
        times=times,
    )


if __name__ == "__main__":
    build(sys.argv[1])
