"""Optional live-extraction parity check against stored two-view fits."""

from pathlib import Path
import cv2, numpy as np
from tools.native_joint.short_scale import ShortScale

cv2.setNumThreads(1)
for tag in Path("clips.txt").read_text().split():
    n, start, count = tag.split(":")
    root = Path("../twig-scale-night-20261221/frames") / n
    a = dict(np.load("inputs/test_" + n + ".npz"))
    s = ShortScale(a["K"], a["T"], a["stamps"], a["rates"], a["fxB"])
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
    for k, t in enumerate(a["time"]):
        im, r = [
            cv2.imread(str(root / f"{k + int(start):05d}-{side}.png"), 0)
            for side in (0, 1)
        ]
        disp = stereo.compute(im, r) / 16
        s.push(k, t, im, np.where(disp > 0.5, (disp + a["offset"]) / a["fxB"], 0))
    est = np.asarray(list(s.pairs.values()))
    obs = np.load("measurements/test_" + n + "_cal.npy")
    print(n, len(est), np.max(abs(est - obs), axis=0), flush=True)
    np.testing.assert_allclose(est, obs, atol=1.0e-7, rtol=1.0e-7)
