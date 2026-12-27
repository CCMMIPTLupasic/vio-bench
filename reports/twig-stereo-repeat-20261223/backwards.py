"""Re-track current source pixels into previous images only, retaining a rolling buffer."""

import cv2, numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from cache import ROUTES

cv2.setNumThreads(1)


def inputs(n):
    z = np.load("data/" + n + ".npz")
    if n == "m3ed":
        keys = z["keys"]
        cut = z["cuts"]
        time = z["main_native"][:, 0]
    else:
        cut = np.r_[0, z["cut"]]
        keys = np.arange(len(cut) - 1) * 2
        time = z["init"][:, 0]
    o = z["obs"]
    s = np.repeat(keys, np.diff(cut)) + o[:, 0].astype(int)
    return z, time, o, s


def generate(n):
    z, t, o, s = inputs(n)
    path = Path("../twig-scale-night-20261221/frames") / n.removeprefix("klt-")
    a = np.load(path / "imu.npz")
    fb = float(a["fb"])
    np.testing.assert_allclose(t, a["clock"][: len(t)], rtol=0, atol=1.0e-6)
    st = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=128,
        blockSize=5,
        P1=200,
        P2=800,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        disp12MaxDiff=1,
        mode=2,
    )
    buf = {}
    depth = {}
    track = []
    opt = dict(winSize=(17, 17), maxLevel=3, criteria=(3, 30, 0.01))
    order = np.argsort(s, kind="stable")
    for k in range(len(t)):
        buf[k] = cv2.imread(str(path / f"{k:05d}-0.png"), 0)
        if k % 2 == 0:
            disparity = (
                st.compute(buf[k], cv2.imread(str(path / f"{k:05d}-1.png"), 0)) / 16.0
            )
            depth[k] = np.where(
                disparity > (0.5 if n == "m3ed" else 2), disparity + 1.5, 0.0
            )
        idx = order[np.searchsorted(s[order], k) : np.searchsorted(s[order], k + 1)]
        if len(idx):
            _, first = np.unique(o[idx, 2:4], axis=0, return_index=True)
            idx = idx[first]
            xy = o[idx, 2:4].astype(np.float32)
            if k % 2 == 0:
                x, y = np.rint(xy).astype(int).T
                np.testing.assert_allclose(
                    o[idx, 6] * fb, depth[k][y, x], atol=1.0e-4, rtol=0.0
                )
            for j in range(k - 1, max(-1, k - 9), -1):
                if len(idx) < 6:
                    break
                a, ok, _ = cv2.calcOpticalFlowPyrLK(buf[j + 1], buf[j], xy, None, **opt)
                b, good, _ = cv2.calcOpticalFlowPyrLK(
                    buf[j],
                    buf[j + 1],
                    a,
                    xy.copy(),
                    flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                    **opt,
                )
                keep = (
                    (ok[:, 0] > 0)
                    & (good[:, 0] > 0)
                    & (np.linalg.norm(b - xy, axis=1) < 0.5)
                    & (a >= 13).all(1)
                    & (a < [627, 387]).all(1)
                )
                idx = idx[keep]
                xy = a[keep]
                if j % 2 == 0 and len(idx):
                    x, y = np.rint(xy).astype(int).T
                    track.append(np.c_[idx, np.full(len(idx), j), xy, depth[j][y, x]])
        buf.pop(k - 8, None)
        depth.pop(k - 8, None)
    r = np.vstack(track)
    np.savez_compressed(
        "backward/" + n,
        ix=r[:, 0].astype(np.int32),
        target=r[:, 1].astype(np.int16),
        xy=r[:, 2:4].astype(np.float32),
        d=r[:, 4].astype(np.float32),
    )
    print(n, len(t), len(r), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(generate, ROUTES[:4]))
