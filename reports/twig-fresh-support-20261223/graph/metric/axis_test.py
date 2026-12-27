from metric import *
from concurrent.futures import ProcessPoolExecutor


def run_axis(case):
    s, n = case
    a, m, i, j, ix, g, clock, gt, q = geometry(s, n)
    f = np.diag(a["K"])[:2]
    c = a["K"][:2, 2]
    rays = lambda v: np.c_[(v - c) / f, np.ones(len(v))]
    X = (g[j].inv() * g[i])[ix].apply(rays(a["src"][m]))
    age = a["age"][m]
    w = curve()[age]
    y = a["target"][m]
    rho = a["rho"][m]
    init, _, _ = solve(i, j, len(clock), ix, X, rays(y), g, rho, f, w)
    z = support(a)[m]
    val, N, _ = prior(a)
    same = (val[:, None] * N)[m]
    w0 = 1 / (1 + np.nan_to_num(z[:, 0]) ** 2)
    W = w * w0 * (np.bincount(ix, weights=w) / np.bincount(ix, weights=w * w0))[ix]
    ds = np.load(EXT / s / "samples" / (n + ".npz"))["d"]
    v = g[j[ix]].inv().apply((init[i] - init[j])[ix])
    h = (v[:, :2] * X[:, 2:] - X[:, :2] * v[:, 2:]) * f
    direction = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-10)
    std = np.sqrt(1 + np.maximum(0, age - 2) * (0.28**2 + np.nan_to_num(z[:, 0]) ** 2))
    rows = []
    for mode in ["base", "along", "across"]:
        normal = direction if mode == "along" else direction[:, ::-1] * [1, -1]
        M = (
            np.eye(2)
            + (1 / std - 1)[:, None, None] * normal[:, :, None] * normal[:, None, :]
        )
        if mode == "base":
            p = q
        else:
            p, info = joint(
                i,
                j,
                ix,
                X,
                rays(y - same),
                g,
                rho,
                f,
                float(a["fxB"]),
                W,
                init,
                a["id"][m],
                loops=5000,
                repeat=ds[a["ix"][m]],
                whiten=M,
            )
            assert info["step"] < 1e-5
        x, d, ids, _ = auxiliary(a, p, g, clock, ds)
        u = x > 4
        factor, b, count = robust(x[u], d[u], ids[u], True)
        for k, r in [(mode, 1.0), (mode + "_scaled", factor)]:
            ape, rpe, scale = score(p * r, gt, clock)
            rows.append(
                dict(
                    series=s,
                    route=n,
                    platform="spot" if n.startswith("spot") else "car",
                    mode=k,
                    frames=len(p),
                    factor=r,
                    bias=b,
                    tracks=count,
                    ape=ape,
                    rpe=rpe,
                    scale=scale,
                )
            )
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(run_axis, cases()), [])
    save("axis", rows)
    compare(rows)
