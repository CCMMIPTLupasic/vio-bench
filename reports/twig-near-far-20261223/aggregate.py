"""Estimate disparity and along-flow error over completed 6-second windows."""

from depth import ROUTES, KINDS, CASES
import numpy as np
from experiment import save
from concurrent.futures import ProcessPoolExecutor

METHODS = KINDS + ["joint"]


def joint(w):
    b, z = w[:, :, 3:, :].reshape(-1, 6)[:, [0, 5]].T
    good = np.isfinite(b) & (z > 0.03) & (z < 4.0)
    b, z = b[good], z[good]
    if len(b) < 20 or np.std(z) < 0.08:
        return np.nan, np.nan
    A = np.c_[np.ones(len(z)), -z]
    theta = np.array([np.median(b), 0.0])
    for _ in range(6):
        w = 1 / (1 + ((b - A @ theta) / 0.5) ** 2)
        theta = np.linalg.solve((A.T * w) @ A, (A.T * w) @ b)
    return theta


def estimate(v):
    out = []
    for i in range(len(KINDS)):
        b = v[:, :, i, 0]
        b = b[np.isfinite(b)]
        out.append(np.median(b) if len(b) >= 12 else np.nan)
    return np.array([*out, *joint(v)])


def stream(v, width=25):
    last = np.zeros(4)
    result = []
    for i in range(len(v)):
        if i >= width:
            b = estimate(v[i - width : i])[:4]
            last = np.where(np.isfinite(b), b, last)
        result.append(last.copy())
    return np.array(result)


def evaluate(n):
    z = dict(np.load("votes/" + n + ".npz"))
    results = []
    for case, v in z.items():
        for j in range(25, len(v) + 1, 25):
            r = estimate(v[j - 25 : j])
            results.append(
                dict(route=n, case=case, end=j, **dict(zip(METHODS + ["flow"], r)))
            )
    # Fixed ±0.5 px limits. Hold previous estimate on insufficient support.
    clean = stream(z["clean"])
    np.save("logs/" + n + "-bias", clean)
    for k, m in enumerate(METHODS):
        np.save("logs/" + n + "-" + m, -np.clip(clean[:, k], -0.5, 0.5))
    np.save("logs/" + n + "-fixed", np.full(len(clean), -0.2))
    for c, shift in [
        ("neg", -0.25),
        ("pos", 0.25),
        ("jump", np.where((np.arange(len(clean)) // 100) % 2, -0.25, 0.25)),
    ]:
        predicted = stream(z[c])
        for k in [2, 3]:
            np.save(
                "logs/" + n + "-" + METHODS[k] + "_" + c,
                shift - np.clip(predicted[:, k], -0.5, 0.5),
            )
    return results


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(evaluate, ROUTES), [])
    save("windows", rows)
    summary = []
    for n in ROUTES:
        for method in METHODS + ["flow"]:
            M = np.array(
                [
                    [r[method] for r in rows if r["route"] == n and r["case"] == c]
                    for c in CASES
                ]
            )
            ref = M[0]
            vals = {c: np.nanmedian(x - ref) for c, x in zip(CASES[1:], M[1:])}
            summary.append(
                dict(
                    route=n,
                    method=method,
                    total=len(ref),
                    used=np.isfinite(ref).sum(),
                    median=np.nanmedian(ref),
                    **vals,
                )
            )
            if method in ("matched", "joint", "flow"):
                print(
                    n,
                    method,
                    np.isfinite(ref).sum(),
                    len(ref),
                    np.round([np.nanmedian(ref), *vals.values()], 3),
                )
    save("response", summary)
