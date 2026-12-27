"""One-time conversion. The archive includes the converted arrays."""

from pathlib import Path
import numpy as np

root = Path("../twig-temporal-split-20261223")
for f in sorted((root / "first/inputs").glob("*.npz")):
    n = f.stem
    if "lidar" in n:
        continue
    k = np.load("../twig-tracker-roles-20261223/data/klt-" + n + ".npz")
    ts = k["live"][:, 0]
    cuts = np.r_[0, k["cut"]]
    obs = k["obs"]
    for r in ["first", "second", "test", "confirm", "fresh", "fresh2"]:
        base = root / r
        file = base / "inputs" / f.name
        if not file.exists():
            continue
        a = dict(np.load(file))
        np.testing.assert_allclose(a["K"], k["K"])
        np.testing.assert_allclose(a["T"], k["T"], atol=1e-8)
        np.testing.assert_allclose(a["fxB"], k["fb"])
        assert a["offset"] == (0 if n.startswith("spot") else 1.5)
        ix = abs(a["time"][:, None] - ts).argmin(1)
        assert (np.diff(ix) == 1).all()
        np.testing.assert_allclose(ts[ix], a["time"], rtol=0, atol=1.0e-7)
        short = []
        for i in ix[:-1]:
            j = i // 2
            u = obs[cuts[j] : cuts[j + 1]]
            short.append(u[(u[:, 0] == i % 2) & (u[:, 1] == i % 2 + 1), 2:])
        z = np.load(base / "repeat" / f.name)
        d = np.zeros(len(a["obs"]), np.float32)
        d[z["ix"]] = z["d"]
        p = a["points"]
        o = a["obs"]
        ids, t = o[:, :2].astype(int).T
        age = t - p[ids, 0]
        keep = ((p[ids, 4] == 1) & (age <= 8)) | (age <= 2)
        assert (age[keep] >= 1).all()
        out = f"inputs/{n}-{r}"
        gt = a.pop("gt")
        if r == "first":
            patch = dict(np.load(base / "inputs" / (n + "_lidar.npz")))
        else:
            patch = {}
        np.savez_compressed(out + "_truth", gt=gt, **patch)
        a.pop("timing")
        a.update(
            obs=o[keep, :4],
            repeat=d[keep],
            short=np.vstack(short),
            cuts=np.r_[0, np.cumsum(list(map(len, short)))],
        )
        np.savez_compressed(out, **a)
        print(n, r, min(map(len, short)), sum(len(x) < 12 for x in short), flush=True)
