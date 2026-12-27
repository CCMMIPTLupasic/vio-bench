import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from graph_test import solve, evaluate
from fusion import combine, as_length
import csv, sys


def prepare(n):
    a = dict(np.load("inputs/" + n + ".npz"))
    i = int(n.split("-")[1]) // 4
    s = slice(i, i + len(a["time"]) - 1)
    bank = np.load("banks.npy")[s]
    orient = a["visual"]
    R = orient[:-1].transpose(0, 2, 1) @ orient[1:]
    from fusion import smooth

    a["smooth"] = smooth(bank, R, a["time"])
    a["vec"] = combine(bank, R, a["time"])
    a["plain"] = combine(bank, R, a["time"], history=False)
    a["constant"] = combine(bank, R, a["time"], uniform=True)
    a["len"] = as_length(a["vec"])
    a["mask"] = np.load("masked.npy")[s]
    return a


def integrate_steps(cam, obs):
    return np.vstack(
        [np.zeros(3), np.cumsum(np.einsum("ijk,ik->ij", cam[:-1], obs[:, :3]), axis=0)]
    )


def trial(n):
    a = prepare(n)
    gt = a.pop("gt")
    rows = []
    for mode in ("plain", "vec", "smooth"):
        cam = a["visual"]
        p = integrate_steps(cam, a[mode])
        np.savez_compressed(f"paths/{n}_direct+{mode}_0", p=p, cam=cam)
        rows.append(
            dict(
                name=n,
                mode="direct+" + mode,
                iterations=0,
                failed=0,
                obs=0,
                **evaluate(gt, a["time"], p, cam, a),
            )
        )
    for limit in (2, 8):
        for mode in (
            "base",
            "cal",
            "mask",
            "plain",
            "constant",
            "len",
            "vec",
            "smooth",
            "seedonly+smooth",
            "seedonly+vec",
            "seedonly+plain",
            "seedonlySoft+smooth",
            "seed+vec",
            "seed+smooth",
        ):
            p, cam, failed, count = solve(
                n,
                a,
                mode if mode.startswith("seed") or mode == "base" else "base+" + mode,
                limit,
                last=len(a["time"]) - 10,
            )
            error = evaluate(gt, a["time"], p, cam, a)
            np.savez_compressed(f"paths/{n}_{mode}_{limit}", p=p, cam=cam)
            rows.append(
                dict(
                    name=n,
                    mode=mode,
                    iterations=limit,
                    failed=failed,
                    obs=count,
                    **error,
                )
            )
            print(
                n,
                limit,
                mode,
                round(error["ape"], 4),
                round(error["scale"], 2),
                failed,
                flush=True,
            )
    return rows


if __name__ == "__main__":
    new = "test" in sys.argv
    names = (
        ["terra-" + s.split(":")[1] for s in Path("clips.txt").read_text().split()]
        if new
        else ["terra-900", "terra-2340"]
    )
    Path("paths").mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(trial, names), [])
    with open("test.csv" if new else "dev.csv", "w") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)
