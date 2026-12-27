import torch

import experimental_revision as rm
from experiment import NAMES, Graph, ProcessPoolExecutor, csv, load, np, score

old = rm.anchor_depth_whitener


def task(n):
    a = load(n)
    results = []
    for rule in ["pixel", "all_pixels", "perp", "late_stereo"]:

        def select(M, pixel_jac, depth_jac, age, frames):
            if rule == "late_stereo":
                return M
            B = M.clone()
            scale = (frames / age.to(M.dtype).clamp_min(frames)).sqrt()
            if rule == "all_pixels":
                B[:, :2] *= scale[:, None, None]
            else:
                d = M[:, :2, :2] @ pixel_jac
                if rule == "perp":
                    d = torch.cat((-d[:, 1:], d[:, :1]), dim=1)
                length = torch.linalg.vector_norm(d, dim=1, keepdim=True)
                u = torch.where(length > 1e-8, d / length.clamp_min(1e-8), 0.0)
                B[:, :2] += (
                    (scale - 1)[:, None, None] * u * (u.transpose(1, 2) @ M[:, :2])
                )
            return B

        rm.anchor_depth_whitener = select
        g = Graph(a)
        if rule == "late_stereo":
            g.stereo = dict(
                g.stereo,
                precision=g.stereo["precision"] * np.where(g.age > 3, 2.0, 1.0),
            )
        x, r = g.solve(1, 96)
        assert r["valid"] == sum(g.use)
        for limit in [2, 8, 24, 96]:
            z = g.checkpoints.get(limit, x)
            results.append(dict(route=n, rule=rule, limit=limit, **score(a, g, z), **r))
        print(n, rule, round(results[-1]["ape"], 6), r["iters"], r["alpha"], flush=True)
    rm.anchor_depth_whitener = old
    return results


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(task, NAMES), [])
    with open("selective.csv", "w") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)
