from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import csv, sys
import numpy as np
from unittest.mock import patch
from tools.native_joint import revision_model as revision
from production import score
from rolling import solve

src = Path(".") if Path("windows").exists() else Path("../../twig-scale-sign-20261223")


def gaussian(residual, dimensions, *, degrees_of_freedom):
    return 0.5 * residual.square().sum(-1), residual.new_ones(residual.shape[0])


def task(n):
    a = dict(np.load(src / "inputs" / (n + ".npz")))
    gt = a.pop("gt")
    rows = []
    ref = {
        int(r["steps"]): r
        for file in ("dev.csv", "test.csv")
        for r in csv.DictReader(Path(file).read_text().splitlines())
        if r["route"] == n and r["mode"] == "base"
    }
    for limit in (2, 8):
        for mode in ("V0", "V1", "V2", "V3"):
            with patch.object(
                revision,
                "student_t_torch",
                gaussian if mode == "V3" else revision.student_t_torch,
            ):
                p, failed, total = solve(n, a, mode, limit, last=len(a["time"]) - 10)
            r = score(
                dict(gt=gt, T=a["T"]),
                SimpleNamespace(time=a["time"], unpack=lambda x: (x, None, None)),
                p,
            )
            if mode == "V0":
                baseline = r["ape"]
                count = total
                if limit in ref:
                    np.testing.assert_allclose(
                        baseline, float(ref[limit]["ape"]), atol=1.0e-7, rtol=0.0
                    )
            assert count == total and np.isfinite(p).all()
            print(n, limit, mode, round(r["ape"], 5), failed, flush=True)
            rows.append(
                dict(
                    route=n,
                    steps=limit,
                    mode=mode,
                    failed=failed,
                    obs=total,
                    **r,
                    pct=100 * (r["ape"] / baseline - 1),
                )
            )
            np.save(f"paths/{n}_{limit}_{mode}.npy", p)
    return rows


if __name__ == "__main__":
    Path("paths").mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        rows = sum(
            pool.map(
                task,
                sys.argv[1:] or sorted(p.stem for p in (src / "inputs").glob("*.npz")),
            ),
            [],
        )
    with open("visual.csv", "w") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
