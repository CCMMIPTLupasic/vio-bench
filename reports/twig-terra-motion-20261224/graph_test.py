from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from rolling import solve
from ape_metric import align, norm, rms
import sys, csv


def evaluate(gt, t, p, cam, a):
    assert t.min() >= gt[0, 0] and t.max() <= gt[-1, 0]
    ref = np.column_stack([np.interp(t, gt[:, 0], v) for v in gt[:, 1:4].T])
    body = cam @ a["T"][:3, :3].T
    pred = p + np.einsum("ijk,k->ij", body, a["lever"] - a["T"][:3, 3])
    e = align(pred, ref) - ref
    lag = round(2.0 / np.median(np.diff(t)))
    c = norm(ref[lag:] - ref[:-lag])
    d = norm(pred[lag:] - pred[:-lag])
    ok = c > 0.5
    scale = 100 * np.sqrt(np.mean((d[ok] / c[ok] - 1) ** 2)) if ok.any() else np.nan
    return dict(
        ape=rms(e),
        p95=np.percentile(norm(e), 95),
        ref_span=norm(ref - ref[:1]).max(),
        lag=lag,
        chords=int(ok.sum()),
        scale=scale,
    )


def run(n):
    rows = []
    a = dict(np.load(f"inputs/{n}.npz"))
    gt = a.pop("gt")
    for iters in (2, 8):
        for mode in ("base", "base+cal", "quarter", "quarter+cal"):
            p, cam, failed, count = solve(n, a, mode, iters, last=len(a["time"]) - 10)
            error = evaluate(gt, a["time"], p, cam, a)
            np.savez_compressed(f"paths/{n}_{mode}_{iters}", p=p, cam=cam)
            rows.append(
                dict(
                    name=n,
                    mode=mode,
                    iterations=iters,
                    failed=failed,
                    obs=count,
                    **error,
                )
            )
            print(n, iters, mode, round(error["ape"], 5), failed, flush=True)
    return rows


if __name__ == "__main__":
    Path("paths").mkdir(exist_ok=True)
    names = [
        p.stem
        for p in sorted(Path("inputs").glob("*.npz"))
        if not sys.argv[1:] or p.stem.split("-")[0] in sys.argv[1:]
    ]
    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(run, names), [])
    with open(("partial" if sys.argv[1:] else "graph") + ".csv", "w") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)
