"""Reference measures for retained links only, with no reference input to the optimizer."""

from clips import *
from scipy.spatial.transform import Slerp


def task(n):
    a = dict(np.load("inputs/" + n + ".npz"))
    g = Graph(a)
    gt = a["gt"]
    t = g.time
    body = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:]))(t)
    cam = body * Rotation.from_matrix(a["T"][:3, :3])
    pos = np.column_stack(
        [np.interp(t, gt[:, 0], col) for col in gt[:, 1:4].T]
    ) + body.apply(a["T"][:3, 3])
    rays = (cam[g.j].inv() * cam[g.i]).apply(g.rays)
    tr = cam[g.j].inv().apply(pos[g.i] - pos[g.j])
    line = np.cross(rays, tr)
    normal = line[:, :2] / g.f
    perp = abs(np.sum((g.target - g.c) * normal, axis=1) + line[:, 2]) / np.maximum(
        1e-10, norm(normal)
    )
    active = (g.age >= 5) & g.use
    scores = {}
    for mode in ("base", "split"):
        x = np.load(f"paths/{n}_100_24_{mode}.npy")
        m = g.model(mode)
        _, _, w, _ = g.linearize(m, x)
        scores[mode] = w / 1.5
    was = scores["base"][:, 0] >= 0.5
    along, cross = (scores["split"] >= 0.5).T
    out = []
    for label, idx in [
        ("all", active),
        ("old", was),
        ("new_any", ~was & (along | cross)),
        ("new_across", ~was & cross),
        ("new_along_only", ~was & along & ~cross),
        ("lost", was & ~along & ~cross),
        ("still_low", ~was & ~(along | cross)),
        ("new_both", ~was & along & cross),
    ]:
        e = perp[idx & active]
        out.append(
            dict(
                route=n,
                subset=label,
                n=len(e),
                ok2=int(sum(e <= 2)),
                med=np.median(e) if len(e) else None,
            )
        )
    return out


if __name__ == "__main__":
    rows = sum([task(n) for n in NAMES], [])
    save("quality", rows)
    for k in dict.fromkeys(r["subset"] for r in rows):
        s = [r for r in rows if r["subset"] == k]
        print(k, sum(r["n"] for r in s), sum(r["ok2"] for r in s))
