"""Optional refresh from neighbouring archives. Inputs are already bundled."""

import numpy as np
from registered_depth import inverse_depth_prior
from pathlib import Path

for name in ["winter", "summer"]:
    root = Path("../vio-joint-development-20261211/diagnostic") / name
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

            out = Path(f"inputs/{name}_{pkt}_{k:02}.npz")
            if k % 2 == 0:
                np.testing.assert_array_equal(np.load(out)["ct"], ct)
            np.savez_compressed(
                out,
                ct=ct,
                i=i,
                ids=ids,
                age=k + 1 - q["queries"][0, ids, 0],
                confidence=q["confidence"][0, k + 1, ids],
            )
