from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
from rolling import solve
from production import score
from stats import save
from long_graph import NAMES


def run(args):
    n, modes, limits = args
    a = dict(np.load("inputs/" + n + ".npz"))
    gt = a.pop("gt")
    for key in set(m.split("+")[1] for m in modes if "+" in m):
        a[key] = np.load(f"measurements/{n}_{key}.npy")
    results = []
    for limit in limits:
        for mode in modes:
            p, failed, total = solve(n, a, mode, limit, last=len(a["time"]) - 10)
            np.save(f"paths/{n}_{mode}_{limit}", p)
            r = score(
                dict(gt=gt, T=a["T"]),
                SimpleNamespace(time=a["time"], unpack=lambda x: (x, None, None)),
                p,
            )
            print(
                n,
                limit,
                mode,
                round(r["ape"], 6),
                round(r["signed2"], 3),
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
    tag = sys.argv[1]
    modes = sys.argv[2:]
    limits = [2, 8] if tag == "test" else [2]
    names = [
        s + n for s in (["test_"] if tag == "test" else ["", "fresh_"]) for n in NAMES
    ]
    with ProcessPoolExecutor(3) as pool:
        save(tag, sum(pool.map(run, [(n, modes, limits) for n in names]), []))
