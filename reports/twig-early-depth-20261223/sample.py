"""Recover target stereo from the same raw frames as the archived CT3 windows."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tools.native_joint.uncertainty import local_depth_geometry

cv2.setNumThreads(1)


def task(spec):
    n, start, count = spec.split(":")
    root = Path("../twig-scale-night-20261221/frames") / (
        "m3ed" if n.startswith("path") else n
    )
    a = dict(np.load("inputs/" + n + ".npz"))
    fb = float(a["fxB"])
    offset = float(a["offset"])
    assert offset == (0 if n.startswith("spot") else 1.5)
    np.testing.assert_allclose(
        np.load(root / "imu.npz")["clock"][int(start) : int(start) + int(count)],
        a["time"],
    )
    m = a["meta"]
    sel = a["rho"] > 0
    i, j = m["source"][sel].astype(int), m["target"][sel].astype(int)
    z = a["coords"][sel]
    cnt = a["count"][sel].astype(int)
    target = z[np.arange(len(z)), cnt - 1]
    d = np.nan_to_num(z - np.nanmean(z, 1, keepdims=True))
    C = (
        np.eye(2)
        + np.einsum("nki,nkj->nij", d, d) / np.maximum(cnt - 1, 1)[:, None, None]
    )
    pm = np.zeros(len(j))
    rm = pm.copy()
    extra = pm.copy()
    grad = np.zeros((len(j), 2))
    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=128,
        blockSize=5,
        P1=200,
        P2=800,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        disp12MaxDiff=1,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    for k in range(int(count)):
        left, right = [
            cv2.imread(str(root / f"{int(start) + k:05d}-{side}.png"), 0)
            for side in [0, 1]
        ]
        disp = stereo.compute(left, right) / 16
        rho = np.where(disp > 0.5, (disp + offset) / fb, 0.0)
        prec = (rho > 0) * (fb / 0.5) ** 2
        u, v = a["src"][sel][i == k].astype(int).T
        np.testing.assert_allclose(rho[v, u], a["rho"][sel][i == k])
        xy = target[j == k]
        grad[j == k], extra[j == k], _ = local_depth_geometry(rho, prec, xy, C[j == k])
        u, v = np.rint(xy).astype(int).T
        use = (xy >= 0).all(1) & (u < rho.shape[1]) & (v < rho.shape[0])
        idx = np.flatnonzero(j == k)[use]
        rm[idx] = rho[v[use], u[use]]
        pm[idx] = prec[v[use], u[use]]
    np.savez_compressed(
        "inputs/" + n + "_stereo", rho=rm, precision=pm, gradient=grad, extra=extra
    )
    print(n, len(j), (pm > 0).sum(), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(
            pool.map(
                task,
                Path("../twig-ct3-transfer-20261222/clips.txt").read_text().split(),
            )
        )
