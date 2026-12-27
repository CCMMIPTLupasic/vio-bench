"""Pack causal terminal observations separately from all reference measurements."""

from pathlib import Path

import numpy as np

src = Path("../twig-ct3-transfer-20261222")
stereo = Path("../twig-stereo-repeat-20261223/inputs")
Path("inputs").mkdir(exist_ok=True)
for spec in (src / "clips.txt").read_text().split():
    n, start, length = spec.split(":")
    a = dict(np.load(stereo / (n + ".npz")))
    p = a["points"]
    keep = p[:, 4] == 1
    s, xx, yy, rho, _ = p[keep].T
    s = s.astype(int)
    np.testing.assert_array_equal(s, np.repeat(np.arange(0, 84, 2), 100))
    uv = np.c_[xx, yy]
    ids = np.cumsum(keep) - 1
    # Retain ALL queries, including tracks that are invisible in all windows.
    ct = np.full((len(uv), 5, 2), np.nan)
    rev = np.full_like(ct, np.nan)
    lk = np.full_like(ct, np.nan)
    for k in range(0, 76, 2):
        data = np.load(src / "runs" / f"{n}-{start}" / f"{k:04d}.npz")
        q = data["queries"]
        key = (k + q[:, 0].astype(int)) // 2 * 100 + np.arange(len(q)) % 100
        np.testing.assert_array_equal(uv[key], q[:, 1:])
        col = (9 - q[:, 0].astype(int)) // 2
        for array, t in [(ct, 9), (rev, 7)]:
            use = data["vis"][t] & (q[:, 0] < t)
            array[key[use], col[use]] = data["tracks"][t, use]
    obs = a["obs"]
    ix = obs[:, 0].astype(int)
    age = obs[:, 1].astype(int) - p[ix, 0].astype(int)
    good = keep[ix] & (age % 2 == 1) & (obs[:, 4] <= 0.5)
    lk[ids[ix[good]], age[good] // 2] = obs[good, 2:4]
    # Check archived birth disparity (already corrected) against the original transfer run.
    prev = np.load(src / "inputs" / f"{n}.npz")
    m = prev["meta"]
    pid = m["point_id"].astype(int)
    old = pid // 200 * 100 + pid % 100
    np.testing.assert_allclose(rho[old], prev["rho"], atol=1.0e-8)
    np.testing.assert_allclose(a["time"], prev["time"])
    assert a["offset"] == (0.0 if n.startswith("spot") else 1.5)
    np.savez_compressed(
        "inputs/" + n,
        source=s,
        uv=uv,
        disparity=rho * a["fxB"],
        ct=ct,
        lk=lk,
        revision=rev,
        **{k: a[k] for k in ("stamps", "rates", "K", "T", "time", "fxB", "offset")},
    )
    lidar = np.load(stereo / (n + "_lidar.npz"))
    patches = lidar["patch"].astype(float)
    stable = ((patches > 0).sum(1) >= 5) & (
        patches.max(1) < 1.1 * np.where(patches > 0, patches, np.inf).min(1)
    )
    ref = np.full(len(p), np.nan)
    ref[lidar["ids"][stable]] = np.nanmedian(
        np.where(patches[stable] > 0, patches[stable], np.nan), 1
    )
    ref = ref[keep]
    ref[(ref <= 0.025) | (ref >= 1)] = np.nan
    np.savez_compressed("inputs/" + n + "_ref", gt=a["gt"], lidar=ref)
    print(
        n,
        np.isfinite(ct[:, :, 0]).sum(),
        np.isfinite(lk[:, :, 0]).sum(),
        np.isfinite(ref).sum(),
    )
