from experiment import data
from proposals import norm
from pipeline import NAMES, save
import numpy as np


def blocks(n):
    a, _, _, _ = data(n)
    v = dict(np.load("cache/" + n + "_blend.npz"))
    r = dict(np.load("cache/" + n + "_results.npz"))
    gt = np.load("inputs/" + n + "_truth.npy")
    d = norm(np.diff(gt, axis=0))
    j = np.flatnonzero(np.isfinite(d) & np.isfinite(v["uniform_0"][:, 0]))
    t = np.r_[0, np.cumsum(a["dt"][j])[:-1]]
    out = []
    for b in np.unique(t // 10):
        ix = j[t // 10 == b]

        def err(x):
            return np.mean(np.abs(norm(x[ix]) * a["dt"][ix] - d[ix])) * 1000

        out.append(
            dict(
                scene=n,
                block=int(b),
                start=ix[0],
                end=ix[-1],
                n=len(ix),
                **{
                    k: err(v[k])
                    for k in ["uniform_0", "density_0", "density_0.75", "density_1"]
                },
                rank3=err(r["local3r"]),
                rank2=err(r["local2r"]),
            )
        )
    for k, l in [("density_0.75", "density_0"), ("rank2", "rank3")]:
        delta = np.array([r[k] - r[l] for r in out])
        print(
            n,
            k,
            l,
            (delta < 0).sum(),
            len(out),
            np.round([delta.min(), np.median(delta), delta.max()], 3),
        )
    return out


if __name__ == "__main__":
    save("blocks", sum([blocks(n) for n in NAMES], []))
