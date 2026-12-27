"""Freeze adjacent short tracks, gyro increments and test references separately."""

import numpy as np
from motion_bias import Rotation, integrate
from registered_depth import inverse_depth_prior
from pathlib import Path

for name in ["winter", "summer", "m3ed"]:
    z = np.load("../twig-tracker-roles-20261223/data/" + name + ".npz")
    ts = z["live"][:, 0]
    T = z["T"]
    if name != "m3ed":
        root = Path("../vio-joint-development-20261211/diagnostic") / name
        t = np.loadtxt(root / "metadata/data.csv", delimiter=",", usecols=0) * 1e-9
        np.testing.assert_allclose(ts, t, atol=5.0e-7, rtol=0)
        ts = t
    first = z["keys"][0]
    A = integrate(ts[first:], z["stamps"], z["rates"]) * Rotation.from_matrix(T[:3, :3])
    rot = np.tile(np.eye(3), (len(ts) - 1, 1, 1))
    rot[first:] = (A[1:].inv() * A[:-1]).as_matrix()
    rows = z["obs"]
    batch = np.repeat(z["keys"], np.diff(z["cuts"]))
    use = (rows[:, 1] > rows[:, 0]) & (batch + rows[:, 1] < len(ts))
    ix = batch[use] + rows[use, 0].astype(int)
    cuts = np.r_[0, np.bincount(ix, minlength=len(ts) - 1).cumsum()]
    obs = rows[use, 2:][ix.argsort(kind="stable")]
    lever = T[:3, :3].T @ (z["lever"] - T[:3, 3])
    np.savez_compressed(
        "inputs/" + name + ".npz",
        cuts=cuts,
        obs=obs,
        K=z["K"],
        R=rot,
        lever=lever,
        dt=np.diff(ts),
    )
    g = z["gt"]
    pp = np.stack([np.interp(ts, g[:, 0], c) for c in g[:, 1:4].T], 1)
    true = np.linalg.norm(np.diff(pp, axis=0), axis=1)
    true[(ts[:-1] < g[0, 0]) | (ts[1:] > g[-1, 0])] = np.nan
    np.save("inputs/" + name + "_truth.npy", true)
    print(name, len(obs), len(true))
    if name == "m3ed":
        continue
    for path in sorted((root / "track_cache").glob("*.npz")):
        pkt = int(path.stem.split("_")[-1])
        q = np.load(path)
        for k in range(0, 12, 2):
            i = pkt - 12 + k
            uv, v = q["tracks"][0, k : k + 2].astype(float)
            ok = (q["visibility"][0, k : k + 2] > 0.5).all(0) & (
                q["queries"][0, :, 0] <= k
            )
            for xy in [uv, v]:
                ok &= (xy >= 20).all(1) & (xy < [620, 380]).all(1)
            ids = np.flatnonzero(ok)
            depth = np.load(root / f"depth/{i}.npz")["depth_m"]
            rho, _ = inverse_depth_prior(
                depth, z_min=0.3, z_max=40, sigma_abs_m=0.03, sigma_rel=0.02
            )
            x, y = np.rint(uv[ids]).astype(int).T
            ids = ids[rho[y, x] > 0]
            x, y = np.rint(uv[ids]).astype(int).T
            ct = np.c_[uv[ids], v[ids], rho[y, x]]
            if k == 10 and pkt in (769, 805):
                orig = np.load(f"../twig-support-20261223/inputs/winter{pkt}.npz")
                np.testing.assert_array_equal(ct, orig["ct"])
                np.testing.assert_allclose(rot[i], orig["R"], atol=1.0e-10)
            np.savez_compressed(f"inputs/{name}_{pkt}_{k:02}.npz", ct=ct, i=i)
