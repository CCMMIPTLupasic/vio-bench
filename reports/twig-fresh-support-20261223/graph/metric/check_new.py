from metric import *
from local import process
from common import load
from support import support


def prepare(n, start):
    if all(
        Path(f"{d}/{n}.npz").exists() for d in ("inputs", "calc", "repeat", "samples")
    ):
        return
    import extract, stereo, sample

    if not Path(f"inputs/{n}.npz").exists():
        extract.extract(n, start, 84)
    if not Path(f"calc/{n}.npz").exists():
        process(n)
    if not Path(f"repeat/{n}.npz").exists():
        stereo.extract(n, start, 84)
    if not Path(f"samples/{n}.npz").exists():
        sample.extract(n, start, 84)


def check(s, n):
    a, m, i, j, ix, g, clock, gt = setup(n)
    short = setup(n, 2)[-2]
    if not np.array_equal(short, clock):
        use = np.isin(clock, short)
        index = np.cumsum(use) - 1
        keep = use[i] & use[j]
        m[m] = keep[ix]
        ix = (np.cumsum(keep) - 1)[ix[keep[ix]]]
        i, j = index[i[keep]], index[j[keep]]
        clock, gt, g = clock[use], gt[use], g[use]
        np.testing.assert_equal(clock, short)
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
    ds = np.load("samples/" + n + ".npz")["d"]
    np.testing.assert_equal(ds[a["ix"]], np.load("repeat/" + n + ".npz")["d"])
    q, info = joint(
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
    )
    assert info["step"] < 1e-5
    x, d, ids, _ = auxiliary(a, q, g, clock, ds)
    u = x > 4
    np.savez(n + "-result.npz", q=q, clock=clock, gt=gt, x=x, d=d, ids=ids)
    modes = {
        "base": (1.0, 0.0, 0),
        "aux_near": robust(x[u], d[u], ids[u]),
        "aux_near_affine": robust(x[u], d[u], ids[u], True),
    }
    out = []
    for mode, (factor, b, count) in modes.items():
        ape, rpe, scale = score(q * factor, gt, clock)
        out.append(
            dict(
                series=s,
                route=n,
                platform="car",
                mode=mode,
                frames=len(q),
                offset=float(a["offset"]),
                factor=factor,
                bias=b,
                tracks=count,
                ape=ape,
                rpe=rpe,
                scale=scale,
            )
        )
        print(s, n, mode, len(q), factor, ape, scale, flush=True)
    return out


if __name__ == "__main__":
    os.environ.update(
        FRAMES=str(ROOT.parent / "twig-scale-night-20261221/frames"),
        LAST=str(ROOT.parent / "twig-ct3-transfer-20261222"),
        RAW=str(ROOT),
    )
    sys.path.extend([str(ROOT.parent / "twig-temporal-split-20261223"), str(EXT)])
    rows = []
    for s, starts in [("new1", [0, 0, 144, 240]), ("new2", [104, 90, 1190, 1580])]:
        for n, start in zip(["m3ed", "long", "sand", "ponds"], starts):
            for folder in ["inputs", "calc", "repeat", "samples"]:
                (HERE / s / folder).mkdir(exist_ok=True, parents=True)
            os.chdir(HERE / s)
            prepare(n, start)
            rows.extend(check(s, n))
            save("check", rows)
