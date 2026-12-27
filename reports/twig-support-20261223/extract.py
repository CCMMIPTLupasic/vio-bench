from pathlib import Path
import numpy as np
from registered_depth import inverse_depth_prior
from motion_bias import integrate, Rotation

root = Path("../vio-joint-development-20261211/diagnostic/winter")
z = np.load("../twig-tracker-roles-20261223/data/winter.npz")
times = np.loadtxt(root / "metadata/data.csv", delimiter=",", usecols=0) * 1e-9
np.testing.assert_allclose(times, z["live"][:, 0], rtol=0, atol=5.0e-7)
T = z["T"]
for pkt in (769, 805):
    i = pkt - 2
    slot = np.where(z["keys"] == i - 1)[0][0]
    o = z["obs"][slice(*z["cuts"][slot : slot + 2])]
    klt = o[(o[:, 0] == 1) & (o[:, 1] == 2), 2:].astype(float)
    q = np.load(root / f"track_cache/frame_{pkt:06}.npz")
    uv, target = q["tracks"][0, -2:].astype(float)
    visible = (q["visibility"][0, -2:] > 0.5).all(0)
    for xy in [uv, target]:
        visible &= (xy >= 20).all(1) & (xy < [620, 380]).all(1)
    ids = np.flatnonzero(visible)
    depth = np.load(root / f"depth/{i}.npz")["depth_m"]
    x, y = np.rint(klt[:, :2]).astype(int).T
    assert np.max(abs(depth[y, x] * klt[:, 4] - 1)) < 1e-5
    rho, _ = inverse_depth_prior(
        depth, z_min=0.3, z_max=40, sigma_abs_m=0.03, sigma_rel=0.02
    )
    x, y = np.rint(uv[ids]).astype(int).T
    ids = ids[rho[y, x] > 0]
    x, y = np.rint(uv[ids]).astype(int).T
    ct = np.c_[uv[ids], target[ids], rho[y, x]]
    assert len(ct) == {769: 237, 805: 209}[pkt]
    g = z["gt"]
    t = times[i : i + 2]
    true = np.linalg.norm(
        np.diff(np.array([np.interp(t, g[:, 0], col) for col in g[:, 1:4].T]), axis=1)
    )
    R = integrate(t, z["stamps"], z["rates"]) * Rotation.from_matrix(T[:3, :3])
    lever = T[:3, :3].T @ (z["lever"] - T[:3, 3])
    np.savez_compressed(
        f"inputs/winter{pkt}.npz",
        klt=klt,
        ct=ct,
        age=11 - q["queries"][0, ids, 0],
        confidence=q["confidence"][0, -1, ids],
        K=z["K"],
        R=(R[1].inv() * R[0]).as_matrix(),
        lever=lever,
        truth=true,
    )
