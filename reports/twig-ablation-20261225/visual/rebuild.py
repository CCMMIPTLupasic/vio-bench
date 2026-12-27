from pathlib import Path
import cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor
from tools.native_joint.uncertainty import local_depth_geometry
import os

cv2.setNumThreads(1)
src = Path("../../twig-scale-sign-20261223")


def make(path):
    tag = path.stem
    n = tag.split("_", 1)[1] if tag.startswith(("test_", "fresh_")) else tag
    root = Path("../../twig-scale-night-20261221/frames") / n
    clock = np.load(root / "imu.npz")["clock"]
    a = np.load(path)
    indices = clock.searchsorted(a["time"])
    np.testing.assert_allclose(clock[indices], a["time"], rtol=0.0, atol=1.0e-7)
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
    maps = {}
    fb = float(a["fxB"])
    per = {}
    for h, idx in enumerate(indices):
        left, right = [
            cv2.imread(str(root / f"{idx:05d}-{side}.png"), 0) for side in (0, 1)
        ]
        disp = stereo.compute(left, right) / 16
        dep = np.where(disp > 0.5, (disp + float(a["offset"])) / fb, 0.0)
        maps[h] = (dep, (dep > 0) * (fb / 0.5) ** 2)
        if h < 9 or h % 2 == 0:
            continue
        k = h - 9
        b = dict(np.load(src / "windows" / tag / (str(k) + ".npz")))
        xy = b["coords"].astype(float)
        cnt = b["count"].astype(int)
        d = np.nan_to_num(xy - np.nanmean(xy, 1, keepdims=True))
        C = (
            np.eye(2)
            + np.einsum("nki,nkj->nij", d, d) / np.maximum(cnt - 1, 1)[:, None, None]
        )
        target = xy[np.arange(len(cnt)), cnt - 1]
        j = b["meta"]["target"]
        extra = np.zeros(len(j))
        for t in np.unique(j):
            dep, prec = maps[k + t]
            sel = j == t
            g, e, _ = local_depth_geometry(dep, prec, target[sel], C[sel])
            np.testing.assert_allclose(g, b["gradient"][sel], atol=1.0e-9)
            np.testing.assert_allclose(e, b["extra"][sel], atol=1.0e-9)
            _, extra[sel], _ = local_depth_geometry(
                dep, prec, target[sel], np.broadcast_to(np.eye(2), (sel.sum(), 2, 2))
            )
        per[str(k)] = extra
        del maps[k], maps[k + 1]
    np.savez_compressed("extra/" + tag, **per)
    print(tag, len(per), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(make, sorted((src / "inputs").glob("*.npz"))))
