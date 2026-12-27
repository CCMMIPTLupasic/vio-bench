"""One-time export. No picked motion is included."""

from pathlib import Path
import numpy as np

root = Path("../twig-track-belief-20261223")
for n in ["winter", "summer"]:
    a = dict(np.load(root / "inputs" / f"{n}.npz"))
    truth = np.load(root / "inputs" / f"{n}_truth.npy")
    for f in sorted((root / "inputs").glob(n + "_???_??.npz")):
        z = np.load(f)
        i = int(z["i"])
        s = a["obs"][a["cuts"][i] : a["cuts"][i + 1]].astype(float)
        np.savez_compressed(
            "inputs/" + f.stem,
            ct=z["ct"],
            short=s,
            K=a["K"],
            R=a["R"][i],
            lever=a["lever"],
            dt=a["dt"][i],
        )
        np.save("inputs/" + f.stem + "_truth", truth[i])
