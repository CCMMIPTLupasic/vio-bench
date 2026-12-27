"""Fixed lag CPU graph, two new exposures per step, no published pose is revised."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from long_graph import NAMES, Graph, rotations
from production import score
from stats import save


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
        if mode in ("uniform", "source_only", "repeats_only"):
            if mode != "repeats_only":
                g.sd *= np.sqrt(2.0)
            if mode != "source_only":
                ages = np.ones_like(g.age, bool) if mode == "uniform" else g.age <= 3
                g.stereo["precision"] *= np.where(ages, 0.5, 1.0)
            solve_mode = "base"
        x, r = g.solve(solve_mode, limit)
        failed += int(r["alpha"] == 0)
        count += r["valid"]
        p, w, d = g.unpack(x)
        pos[k : k + 10] = pos[k] + np.einsum("ij,nj->ni", F, p)
        cam[k : k + 10] = np.einsum("ij,njk->nik", F, rotations(w, g.cam)[0])
    return pos, failed, count


def task(n):
    a = dict(np.load("inputs/" + n + ".npz"))
    results = []
    for limit in [2, 8]:
        for mode in ["base", "early_stereo"]:
            p, failed, total = solve(n, a, mode, limit)
            np.save(f"paths/{n}_rolling_{mode}_{limit}", p)
            r = score(
                a, SimpleNamespace(time=a["time"], unpack=lambda x: (x, None, None)), p
            )
            print(
                n,
                limit,
                mode,
                round(r["ape"], 5),
                round(r["scale2"], 3),
                failed,
                flush=True,
            )
            results.append(
                dict(
                    route=n,
                    mode=mode,
                    steps=limit,
                    failed=failed,
                    observations=total,
                    **r,
                )
            )
    return results


if __name__ == "__main__":
    Path("paths").mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        save("rolling", sum(pool.map(task, NAMES), []))
