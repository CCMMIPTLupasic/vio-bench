"""Estimate periodic row evidence on an oblique overhead view using depth and intensity."""

import cv2
import numpy as np
from tools.route_map.mapper import rays
from tools.route_map.night.fields import unit
from tools.route_map.night.transfer import P, get, load


def sample(gray, d, K):
    y, x = np.nonzero((d > 4000 / 7.0) & (d < 4000 / 0.5))
    p = rays(np.c_[x, y] * 3, K) * 4000 / d[y, x, None]
    keep = (abs(p[:, 0]) < 3.0) & (p[:, 1] > -0.2) & (p[:, 1] < 2.5)
    return p[keep], gray[3 * y[keep], 3 * x[keep]].astype("f")


def estimate(p, reflectance, direction, down, mode="brightness"):
    if len(p) < 300 or np.linalg.norm(direction) < 1.0e-6:
        return np.full(6, np.nan)
    along = unit(direction)
    cross = unit(np.cross(down, along))
    t = np.einsum("ij,j->i", p, along)
    v = np.einsum("ij,j->i", p, cross)
    h = np.einsum("ij,j->i", p, np.cross(along, cross))
    s = np.round(t / 0.04).astype("i")
    b = np.round(v / 0.04).astype("i")
    ok = (abs(b) < 70) & (s > 0) & (s < 175)
    s = s[ok]
    b = b[ok]
    h = h[ok]
    reflectance = reflectance[ok]
    if len(b) < 300:
        return np.full(6, np.nan)
    counts = np.bincount(s, minlength=175)
    if mode == "height":
        val = h
    elif mode == "brightness":
        val = reflectance
    else:
        raise ValueError(mode)
    centered = val - np.bincount(s, val, minlength=175)[s] / counts[s]
    q = np.clip(centered / max(np.percentile(abs(centered), 75), 1.0e-6), -1.6, 1.6)
    key = s * 512 + b % 512
    grid = (
        np.bincount(key, q, minlength=512**2)
        / np.maximum(1, np.bincount(key, minlength=512**2))
    ).reshape(512, 512)
    F = cv2.dft(grid.astype("f"), flags=cv2.DFT_COMPLEX_OUTPUT) / max(
        1, np.abs(grid).sum()
    )
    x, y = np.meshgrid(np.arange(-26, 27), np.arange(19, 63))
    width = 20.48 / np.hypot(x, y)
    angle = np.arctan2(-x, y)
    c = np.hypot(F[x, y, 0], F[x, y, 1])
    c[~((width >= 0.38) & (width <= 0.95) & (abs(angle) < np.deg2rad(28)))] = 0
    j = np.unravel_index(np.argmax(c), c.shape)
    peak = angle[j]
    phase = np.arctan2(F[x[j], y[j], 1], F[x[j], y[j], 0])
    contrast = c[j] - np.max(c[abs(angle - peak) > 0.11])
    return np.r_[peak, c[j], width[j], phase, contrast, len(b)]


def get_rows(n):
    tr, ids, K, T, off = load(n)
    F = get(n, ids, off)
    d = {}
    for mode in ("brightness", "height"):
        a = []
        for i, (gray, z) in enumerate(F):
            p, r = sample(gray, z, K)
            result = estimate(
                p, r, np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), mode
            )
            a.append(result)
        d[mode] = np.array(a)
        z = d[mode]
        ok = (z[:, 1] > 0.2) & (z[:, 4] > 0.07)
        print(
            n,
            mode,
            sum(ok),
            np.round(np.nanmedian(z[ok, 2]), 2) if ok.any() else None,
            flush=True,
        )
    np.savez(P / (n + "_canopy.npz"), ids=ids, **d)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for n in ("rosario", "park", "garden", "summer", "winter", "m3ed"):
        get_rows(n)
