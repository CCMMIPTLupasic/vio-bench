"""One-time reference export. Only scoring scripts load these positions."""

import numpy as np

for n in ("winter", "summer", "m3ed"):
    gt = np.load("../twig-tracker-roles-20261223/data/" + n + ".npz")["gt"]
    ts = np.load("inputs/" + n + "_imu.npz")["ts"]
    p = np.stack([np.interp(ts, gt[:, 0], v) for v in gt[:, 1:4].T], 1)
    p[(ts < gt[0, 0]) | (ts > gt[-1, 0])] = np.nan
    i = np.isfinite(p[:, 0])
    p -= p[np.where(i)[0][0]]
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(p, axis=0), axis=1),
        np.load("../twig-track-belief-20261223/inputs/" + n + "_truth.npy"),
        atol=1.0e-7,
    )
    np.save("inputs/" + n + "_truth", p)
