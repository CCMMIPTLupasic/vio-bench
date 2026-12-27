import numpy as np
from pathlib import Path
from mixture import fit, norm, prediction


def load(n):
    return dict(np.load("inputs/" + n + ".npz"))


def pair(a, i):
    return a["obs"][a["cuts"][i] : a["cuts"][i + 1]].astype(float)


def steps(a, i, t):
    return norm(a["R"][i] @ a["lever"] + t - a["lever"])


if __name__ == "__main__":
    for name in ["winter", "summer"]:
        a = load(name)
        for f in sorted(Path("inputs").glob(name + "_*.npz")):
            z = np.load(f)
            i = int(z["i"])
            ct = z["ct"]
            lk = pair(a, i)
            fits = [fit(o, a["K"], a["R"][i], 29.449) for o in [ct, lk]]
            print(
                f.stem,
                i,
                len(ct),
                round(np.load("inputs/" + name + "_truth.npy")[i], 3),
                *[
                    None
                    if g is None
                    else [
                        steps(a, i, g.t).round(3).tolist(),
                        g.support.tolist(),
                        int(g.gain),
                        g.validation.tolist(),
                    ]
                    for g in fits
                ],
            )
