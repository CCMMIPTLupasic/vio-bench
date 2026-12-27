"""Fixed lag CPU graph, two new exposures per step, no published pose is revised."""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from long_graph import Graph, rotations


def window(n, a, k):
    src = (
        Path(".")
        if Path("windows").exists()
        else Path("../../twig-scale-sign-20261223")
    )
    b = dict(np.load(src / f"windows/{n}/{k}.npz"))
    b["stereo"] = {key: b.pop(key) for key in ("precision", "gradient", "extra")}
    b["stereo"]["rho"] = b.pop("depth")
    t = a["time"][k : k + 10]
    ix = a["stamps"] <= t[-1]
    b.update(
        K=a["K"],
        T=a["T"],
        time=t,
        fxB=a["fxB"],
        stamps=a["stamps"][ix],
        rates=a["rates"][ix],
    )
    return Graph(b)


def solve(n, a, mode, limit, last=74):
    pos = np.zeros((last + 10, 3))
    cam = np.zeros((last + 10, 3, 3))
    failed = 0
    count = 0
    for k in range(0, last + 1, 2):
        g = window(n, a, k)
        if k:
            # First pose of this window fixes the global frame. Only steps
            # 0 and 1 of the previous window have been published.
            F = cam[k] @ g.cam[0].T
            state = g.x0[: g.np - 3].reshape(-1, 6)
            state[:7, :3] = np.einsum("ij,nj->ni", F.T, pos[k + 1 : k + 8] - pos[k])
            local = np.einsum("ij,njk->nik", F.T, cam[k + 1 : k + 8])
            state[:7, 3:] = Rotation.from_matrix(
                np.einsum("nij,nkj->nik", local, g.cam[1:8])
            ).as_rotvec()
            state[7:, :3] = state[6, :3] + np.array([[1.0], [2.0]]) * (
                state[6, :3] - state[5, :3]
            )
            state[7:, 3:] = state[6, 3:]
        else:
            F = np.eye(3)
        # Keep identical initial support from the common linear stereo solve.
        e, z = g.project(g.x0, False)
        if np.any((z <= 0.05) & g.use):
            g.x0 = g.initial()
        solve_mode = mode
        if mode == "V1":
            with np.load(f"extra/{n}.npz") as z:
                g.stereo["extra"] = z[str(k)]
        if "+" in mode:
            g.anchors = a[mode.split("+")[1]][k : k + 9]
        x, r = g.solve(solve_mode, limit)
        failed += int(r["alpha"] == 0)
        count += r["valid"]
        p, w, d = g.unpack(x)
        pos[k : k + 10] = pos[k] + np.einsum("ij,nj->ni", F, p)
        cam[k : k + 10] = np.einsum("ij,njk->nik", F, rotations(w, g.cam)[0])
    return pos, failed, count
