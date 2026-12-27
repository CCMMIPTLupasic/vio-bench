"""Fixed lag CPU graph, two new exposures per step, no published pose is revised."""

import numpy as np
from scipy.spatial.transform import Rotation

from long_graph import Graph, rotations


def window(n, a, k):
    b = dict(np.load(f"windows/{n}/{k}.npz"))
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
    if "visual" in a:
        b["visual"] = a["visual"][k : k + 10]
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
        solve_mode = "native" if mode.startswith("quarter") else "base"
        if "+" in mode:
            g.anchors = a[mode.split("+")[1]][k : k + 9]
        if mode.startswith("seed"):
            from long_graph import tensor

            key = mode.split("+")[1]
            inc = np.einsum("ijk,ik->ij", g.cam[:-1], a[key][k : k + 9, :3])
            g.x0[: g.np - 3].reshape(-1, 6)[:, :3] = np.cumsum(inc, axis=0)
            g.x0[: g.np - 3].reshape(-1, 6)[:, 3:] = 0.0
            e, z = g.project(g.x0, False)
            if mode.startswith("seedonlySoft"):
                W = g.anchors[:, 3:].reshape(-1, 3, 3)
                U = np.linalg.inv(W)
                var = np.r_[0.0, np.cumsum(np.sum(U * U, axis=(1, 2)) / 3.0)]
                scale = g.f.mean() * g.rho[g.k] / np.maximum(0.05, z)
                px2 = 3.0**2 + scale**2 * (var[g.j] - var[g.i])
                g.trust = tensor(1.0 / (1.0 + np.sum(e[:, :2] ** 2, 1) / (4.0 * px2)))
            g.use = g.use & (z > 0.05)
            g.flag = tensor(g.use[None])
            if mode.startswith("seedonly"):
                g.anchors = None
        x, r = g.solve(solve_mode, limit)
        failed += int(r["alpha"] == 0)
        count += r["valid"]
        p, w, d = g.unpack(x)
        pos[k : k + 10] = pos[k] + np.einsum("ij,nj->ni", F, p)
        cam[k : k + 10] = np.einsum("ij,njk->nik", F, rotations(w, g.cam)[0])
    return pos, cam, failed, count
