"""Visualization cloud. Depth grid input only, not a landmark source for relocalization."""

import zipfile

import cv2
import numpy as np
from tools.route_map.mapper import frames_to_camera, rays
from tools.route_map.run import inputs


def accumulate(xyz, gray, ids, cell=0.1):
    origin = xyz.min(0)
    bins = np.floor((xyz - origin) / cell).astype(np.int64)
    shape = tuple(bins.max(0) + 1)
    key = np.ravel_multi_index(bins.T, shape)
    vk = key * (int(max(ids)) + 1) + ids
    _, first = np.unique(vk, return_index=True)
    _, j, n = np.unique(key[first], return_inverse=True, return_counts=True)
    data = np.c_[xyz[first], gray[first]]
    out = np.array([np.bincount(j, weights=v) / n for v in data.T]).T
    return np.c_[out, n]


def build(n):
    K, T, tr, ts, idx, _, _ = inputs(n)
    m = np.sum(idx < 0.4 * len(tr))
    R, C = frames_to_camera(tr[idx[:m]], T)
    cloud = []
    rgb = []
    labels = []
    with zipfile.ZipFile(n + "_images.zip") as archive:
        for j, i in enumerate(idx[:m]):
            depth = cv2.imdecode(
                np.frombuffer(archive.read(str(i) + ".png"), np.uint8), -1
            )
            img = cv2.imdecode(
                np.frombuffer(archive.read(str(i) + ".jpg"), np.uint8), 0
            )
            rho = depth.astype("f") / 4000
            median = cv2.medianBlur(rho, 3)
            y, x = np.nonzero(
                (rho > 1 / 8.5) & (rho < 1 / 0.45) & (abs(median - rho) < 0.05)
            )
            d = rays(np.c_[x, y] * 3, K) / rho[y, x, None]
            cloud.append(np.einsum("ij,nj->ni", R[j], d) + C[j])
            rgb.append(img[3 * y, 3 * x])
            labels.append(np.full(len(x), j))
    z = accumulate(np.vstack(cloud), np.concatenate(rgb), np.concatenate(labels))
    z = z[z[:, 4] >= 3]
    print(n, len(z), np.percentile(z, [2, 50, 98], axis=0), flush=True)
    np.save(n + "_cloud.npy", z.astype("f"))
    dtype = np.dtype(
        [(k, "<f4") for k in "xyz"] + [(k, "u1") for k in ("red", "green", "blue")]
    )
    dst = np.empty(len(z), dtype=dtype)
    for k, v in zip("xyz", z.T[:3]):
        dst[k] = v
    for k in ("red", "green", "blue"):
        dst[k] = np.clip(z[:, 3], 0, 255)
    with open(n + ".ply", "wb") as f:
        f.write(
            (
                "ply\nformat binary_little_endian 1.0\ncomment TWIG-VIO metric map in estimator axes\nelement vertex "
                + str(len(z))
                + "\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            ).encode()
        )
        dst.tofile(f)


if __name__ == "__main__":
    for n in ("park", "garden"):
        build(n)
