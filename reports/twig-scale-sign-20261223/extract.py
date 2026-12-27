from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from tools.native_joint.packet_scale import track_rows
from tools.native_joint.motion_bias import integrate

cv2.setNumThreads(1)


def extract(tag):
    a = dict(np.load(f"inputs/{tag}.npz"))
    n = tag.split("_", 1)[1] if tag.startswith(("fresh_", "test_")) else tag
    root = Path("../twig-scale-night-20261221/frames") / n
    clock = np.load(root / "imu.npz")["clock"]
    idx = clock.searchsorted(a["time"])
    np.testing.assert_allclose(clock[idx], a["time"], rtol=0, atol=1.0e-7)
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
    W = integrate(a["time"], a["stamps"], a["rates"]).as_matrix() @ a["T"][:3, :3]
    R = W[:-1].transpose(0, 2, 1) @ W[1:]
    rows = []
    for h, k in enumerate(idx):
        im, r = [cv2.imread(str(root / f"{k:05d}-{side}.png"), 0) for side in (0, 1)]
        disp = stereo.compute(im, r) / 16
        corners = cv2.goodFeaturesToTrack(im, 700, 0.005, 10, blockSize=5)
        u = corners[:, 0].astype(float) if corners is not None else np.empty((0, 2))
        u = u[(u > 14).all(1) & (u < np.array(im.shape[::-1]) - 14).all(1)]
        d = disp[tuple(u.astype(int).T[::-1])]
        now = (im, u[d > 0.5], (d[d > 0.5] + a["offset"]) / a["fxB"])
        if h:
            vals = [
                track_rows(l[0], z[0], l[1], l[2], i, 1 - i)
                for i, (l, z) in enumerate([(prev, now), (now, prev)])
            ]
            rows.append(np.vstack(vals))
        prev = now
    np.savez_compressed(
        "short/" + tag,
        rows=np.vstack(rows),
        cut=np.cumsum([0] + list(map(len, rows))),
        R=R,
    )
    print(tag, len(rows), flush=True)


if __name__ == "__main__":
    Path("short").mkdir(exist_ok=True)
    import sys

    tags = [
        p.stem
        for p in Path("inputs").glob("*.npz")
        if p.stem.startswith("test_") == ("test" in sys.argv)
    ]
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(extract, tags))
