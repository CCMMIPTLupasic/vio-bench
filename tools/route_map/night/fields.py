"""Estimate local row direction by the spatial spectrum of a rolling 3-D cloud."""

from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from tools.route_map.mapper import rays
from tools.route_map.night.terra import K, P


def unit(v):
    return v / max(1e-10, np.linalg.norm(v))


def point_cloud(d, K, step=3, near=0.35, far=3.5):
    y, x = np.nonzero((d > 4000 / far) & (d < 4000 / near))
    u = np.column_stack([x, y]) * step
    points = rays(u, K) * (4000.0 / d[y, x])[:, None]
    return points[
        (points[:, 1] < 0.14) & (np.abs(points[:, 0]) < 1.6) & (points[:, 1] > -1.0)
    ][::4]


def spectrum(pts, origin, along, down, low=0.55, high=0.98):
    # Project onto cross-row and along-row coordinates. Count each occupied 5 cm cell once.
    along = unit(along)
    cross = unit(np.cross(down, along))
    v = pts - origin
    a = np.einsum("ij,j->i", v, along)
    b = np.einsum("ij,j->i", v, cross)
    u = np.stack([a, b], axis=1)
    u = u[(abs(b) < 1.65) & (a < 2.8) & (a > -5.8)]
    bins = np.unique(np.round(u / 0.05).astype("i"), axis=0)
    if len(bins) < 90:
        return np.full(6, np.nan)
    f = np.zeros((512, 512), "f")
    f[bins[:, 0], bins[:, 1]] = 1
    F = cv2.dft(f, flags=cv2.DFT_COMPLEX_OUTPUT) / len(bins)
    x, y = np.meshgrid(np.arange(-21, 22), np.arange(19, 52))
    width = 25.6 / np.hypot(x, y)
    angle = np.arctan2(-x, y)
    c = np.hypot(F[x, y, 0], F[x, y, 1])
    c[~((width >= low) & (width <= high) & (abs(angle) < np.deg2rad(28)))] = 0
    j = np.unravel_index(np.argmax(c), c.shape)
    peak = angle[j]
    phase = np.arctan2(F[x[j], y[j], 1], F[x[j], y[j], 0])
    contrast = c[j] - np.max(c[abs(angle - peak) > 0.11])
    return np.r_[peak, c[j], width[j], phase, contrast, len(bins)]


def data():
    with ZipFile(P / "four_rows.zip") as f:
        tr = np.loadtxt(f.open("camera.txt"))
        ids = np.arange(0, len(tr), 4)
        clouds = []
        for i in ids:
            d = cv2.imdecode(np.frombuffer(f.read(str(i) + ".png"), "B"), -1)
            clouds.append(point_cloud(d, K))
    return tr, ids, clouds


def rolling(tr, ids, clouds, window=5):
    R = Rotation.from_quat(tr[ids, 4:8]).as_matrix()
    x = tr[ids, 1:4]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    a = []
    out = []
    for j in range(len(x)):
        a.append(np.einsum("ni,ji->nj", clouds[j], R[j]) + x[j])
        lo = max(0, np.searchsorted(s, s[j] - window), j - 40)
        direction = unit(x[j] - x[lo])
        forward = R[j, :, 2]
        straight = np.linalg.norm(x[j] - x[lo]) / max(0.001, s[j] - s[lo])
        if s[j] - s[lo] < min(window * 0.6, 2.0) or np.dot(forward, direction) < 0.75:
            out.append(np.r_[s[j], straight, direction, np.full(6, np.nan)])
            continue
        pts = np.vstack(a[lo : j + 1])
        z = spectrum(pts, x[j], direction, R[j, :, 1])
        out.append(np.r_[s[j], straight, direction, z])
    return np.array(out)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    tr, ids, c = data()
    for w in (5, 3, 8):
        r = rolling(tr, ids, c, w)
        np.savez(P / f"corn_{w}.npz", ids=ids, values=r)
        print(w, np.nanpercentile(r[:, 5:], (10, 50, 90), axis=0).round(3), flush=True)
