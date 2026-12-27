"""One-time export. Store CoTracker3 targets separately from the features."""

from pathlib import Path
import numpy as np

root = Path("../twig-track-belief-20261223")
for n in ("winter", "summer"):
    a = dict(np.load(root / "inputs" / f"{n}.npz"))
    k = dict(np.load(root / "bank" / f"{n}.npz"))
    p = np.load(root / "bank" / f"{n}_pick.npy")
    for f in sorted((root / "inputs").glob(n + "_???_??.npz")):
        u = np.load(f)
        i = int(u["i"])
        o = u["ct"]
        s = a["obs"][a["cuts"][i] : a["cuts"][i + 1]].astype(float)
        j = p[i]
        assert j >= 0
        x = k["x"][i, [j, 1 - j]]
        t = x[np.isfinite(x[:, 0])] - a["R"][i] @ a["lever"] + a["lever"]
        np.savez_compressed(
            "inputs/" + f.stem,
            src=o[:, [0, 1, 4]],
            K=a["K"],
            R=a["R"][i],
            t=t,
            short=s,
            ids=u["ids"],
            dt=a["dt"][i],
        )
        np.save("inputs/" + f.stem + "_target", o[:, 2:4])
