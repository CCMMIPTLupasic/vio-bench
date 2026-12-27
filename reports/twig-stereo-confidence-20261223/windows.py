"""Extract observations available at the end of each distinct CT3 window."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from tools.native_joint.uncertainty import local_depth_geometry

cv2.setNumThreads(1)


def build(spec):
    n, start, count = spec.split(":")
    root = Path("../twig-scale-night-20261221/frames") / n
    runs = Path("runs") / (n + "-" + start)
    out = Path("windows") / ("fresh_" + n)
    out.mkdir(exist_ok=True, parents=True)
    imu = np.load(root / "imu.npz")
    gtpath = (
        root / "reference.npz"
        if (root / "reference.npz").exists()
        else Path("../twig-parallax-20261221/inputs") / (n + "-ref.npz")
    )
    gt = np.load(gtpath)["gt"]
    t = imu["clock"][int(start) : int(start) + int(count)]
    assert gt[0, 0] <= t[0] and gt[-1, 0] >= t[-1]
    sel = (imu["stamps"] >= t[0] - 0.2) & (imu["stamps"] <= t[-1] + 0.2)
    a = dict(
        time=t,
        T=imu["T"],
        K=imu["K"],
        fxB=imu["fb"],
        offset=0.0 if n.startswith("spot") else 1.5,
        stamps=imu["stamps"][sel],
        rates=imu["rates"][sel],
        gt=gt[(gt[:, 0] >= t[0] - 0.3) & (gt[:, 0] <= t[-1] + 0.3)],
    )
    np.savez_compressed("inputs/fresh_" + n, **a)
    fb = float(a["fxB"])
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
    maps = []
    history = {}
    for frame in range(int(count)):
        left, right = [
            cv2.imread(str(root / f"{int(start) + frame:05d}-{side}.png"), 0)
            for side in [0, 1]
        ]
        disp = stereo.compute(left, right) / 16
        maps.append(np.where(disp > 0.5, (disp + float(a["offset"])) / fb, 0.0))
        if frame < 9 or frame % 2 == 0:
            continue
        k = frame - 9
        z = np.load(runs / f"{k:04d}.npz")
        q = z["queries"]
        assert q.shape == (500, 3)
        assert np.array_equal(q[:, 0], np.repeat(np.arange(0, 10, 2), 100))
        if k:
            np.testing.assert_array_equal(prevq[100:, 1:], q[:-100, 1:])
        prevq = q
        s = q[:, 0].astype(int)
        j, idx = np.where(z["vis"] & (np.arange(10)[:, None] > s))
        i = s[idx]
        src = q[idx, 1:]
        target = z["tracks"][j, idx]
        u, v = src.astype(int).T
        rho = np.array([maps[k + t][y, x] for t, x, y in zip(i, u, v)])
        ok = rho > 0
        i, j, src, target, rho, idx = [x[ok] for x in (i, j, src, target, rho, idx)]
        meta = np.empty(
            len(i), dtype=[(key, "i8") for key in ("point_id", "source", "target")]
        )
        meta["source"] = i
        meta["target"] = j
        meta["point_id"] = idx + 100 * (k // 2)
        xy = np.full((len(i), 5, 2), np.nan)
        for h, (pid, t) in enumerate(zip(meta["point_id"], j + k)):
            prev = history.setdefault((pid, t), [])
            prev.append(target[h])
            xy[h, : len(prev)] = prev
        cnt = np.isfinite(xy[:, :, 0]).sum(1)
        d = np.nan_to_num(xy - np.nanmean(xy, 1, keepdims=True))
        C = (
            np.eye(2)
            + np.einsum("nki,nkj->nij", d, d) / np.maximum(cnt - 1, 1)[:, None, None]
        )
        pm = np.zeros(len(j))
        rm = pm.copy()
        extra = pm.copy()
        grad = np.zeros((len(j), 2))
        for t in np.unique(j):
            dep = maps[k + t]
            prec = (dep > 0) * (fb / 0.5) ** 2
            yx = target[j == t]
            grad[j == t], extra[j == t], _ = local_depth_geometry(
                dep, prec, yx, C[j == t]
            )
            u, v = np.rint(yx).astype(int).T
            use = (yx >= 0).all(1) & (u < dep.shape[1]) & (v < dep.shape[0])
            pick = np.flatnonzero(j == t)[use]
            rm[pick] = dep[v[use], u[use]]
            pm[pick] = prec[v[use], u[use]]
        np.savez_compressed(
            out / f"{k}.npz",
            meta=meta,
            src=src,
            rho=rho,
            coords=xy,
            count=cnt,
            depth=rm,
            precision=pm,
            gradient=grad,
            extra=extra,
        )
    print(n, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(
            pool.map(
                build,
                Path("clips.txt").read_text().split(),
            )
        )
