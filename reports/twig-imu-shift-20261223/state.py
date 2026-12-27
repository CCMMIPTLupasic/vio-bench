"""One-sided disparity calibration from completed nonoverlapping velocity blocks."""

import numpy as np
from scipy.spatial.transform import Rotation
from experiment import ROUTES, save
from pathlib import Path

CODES = ["low", "neg", "ref", "pos", "high"]


def bank(n, center=0):
    return [
        np.load("logs/" + n + "-" + m + ".npy") for m in CODES[1 + center : 4 + center]
    ]


def residual(a, b, c, mode, allow_bias=True):
    n = len(a)
    dt = b[:, 1] - b[:, 0]
    time = (b[:, 0] + b[:, 1]) * 0.5
    tm = time - time.mean()
    # Velocity and the mean of integrated world specific force describe
    # the same interval. Eliminate a free initial velocity and gravity.
    axis = np.column_stack([np.ones(n), tm])
    q = np.linalg.qr(axis)[0]

    def remove(x):
        return x - np.einsum("ij,jk->ik", q, np.einsum("ji,jk->ik", q, x))

    v = remove(b[:, 2:5])
    f = remove(b[:, 5:8])
    dv = remove(2 * (c[:, 2:5] - a[:, 2:5]))
    df = remove(2 * (c[:, 5:8] - a[:, 5:8]))
    x = dv - df
    R = Rotation.from_quat(b[:, 8:12]).as_matrix()
    dR = R * dt[:, None, None]
    B = remove((np.cumsum(dR, axis=0) - dR * 0.5).reshape(n, 9)).reshape(-1, 3)
    if mode == "smooth":
        f = f * 0
        x = dv
    y = f - v
    # Accelerometer bias nuisance with 0.1 m/s^2 SD, and optional free
    # multiplicative scale as an additional nuisance.
    A = np.column_stack((x.ravel(), y.ravel()))
    D = B * 0.1 if allow_bias else B * 0.0
    if mode == "relative":
        D = np.c_[D, v.ravel() * 100.0]
    if mode == "motion":
        x = -0.11 * v
        A[:, 0] = x.ravel()
    if mode == "inertial":
        x = -0.11 * f
        A[:, 0] = x.ravel()
    sigma = 0.12
    H = np.einsum("ni,nj->ij", D, D) + np.eye(D.shape[1]) * sigma**2
    P = np.einsum("ni,nj->ij", D, A)
    S = np.einsum("ni,nj->ij", A, A) - np.einsum("ni,nj->ij", P, np.linalg.solve(H, P))
    info = S[0, 0]
    raw = S[0, 1] / max(info, 1.0e-10)
    std = np.sqrt(
        max(sigma**2, (S[1, 1] - raw * S[0, 1]) / max(1, 3 * n - 10))
        / max(info, 1.0e-10)
    )
    return (
        raw,
        std,
        np.linalg.norm(f) / np.sqrt(n),
        np.linalg.norm(v) / np.sqrt(n),
        np.sqrt(max(info, 0) / n),
    )


def estimate(data, mode="full", size=25, gate=True, allow_bias=True, override=None):
    a, b, c = data
    assert np.array_equal(a[:, :2], b[:, :2]) and np.array_equal(c[:, :2], b[:, :2])
    mu = 0.0
    var = 0.25**2
    out = np.zeros(len(b))
    rows = []
    for j in range(size, len(b) + 1, size):
        sl = slice(j - size, j)
        raw, sd, acc, vis, lever = residual(a[sl], b[sl], c[sl], mode, allow_bias)
        usable = (
            b[sl, 12].mean() >= 0.7
            and b[sl, 13].min() > 0
            and lever > 0.025
            and (acc > 0.15 or mode == "smooth")
        )
        if not gate:
            usable = b[sl, 13].min() > 0 and lever > 0.025
        var = min(0.25**2, var + 0.015**2 * (b[j - 1, 1] - b[j - size, 0]))
        if override is not None:
            raw = override
        if usable:
            # Inflate SD for temporal dependence; cap outlier influence.
            r = (2 * sd) ** 2 + 0.08**2
            innovation = np.clip(raw - mu, -2 * np.sqrt(r + var), 2 * np.sqrt(r + var))
            gain = var / (r + var)
            mu = np.clip(mu + gain * innovation, -0.5, 0.5)
            var *= 1 - gain
        out[j : j + size] = mu
        rows.append(
            dict(
                end=b[j - 1, 1],
                raw=raw,
                se=sd,
                excitation=acc,
                visual=vis,
                leverage=lever,
                used=int(usable),
                shift=mu,
                sd=np.sqrt(var),
            )
        )
    return out, rows


def generate():
    blocks = []
    summary = []
    for n in ROUTES:
        for mode in ["full", "relative", "smooth", "motion", "inertial"]:
            results = []
            for idx in [-1, 0, 1]:
                path, rows = estimate(bank(n, idx), mode)
                results.append(path)
                if idx == 0:
                    blocks.extend(dict(route=n, model=mode, **r) for r in rows)
                    np.save("logs/" + n + "-" + mode, path)
                if mode == "full" and idx != 0:
                    np.save(
                        "logs/" + n + "-" + ("plus" if idx == 1 else "minus"),
                        path + idx * 0.25,
                    )
            lo, mid, hi = results
            after = bank(n)[1][:, 1] - bank(n)[1][0, 0] > 30
            summary.append(
                dict(
                    route=n,
                    model=mode,
                    used=sum(
                        r["used"]
                        for r in blocks
                        if r["route"] == n and r["model"] == mode
                    ),
                    mean=mid.mean(),
                    last=mid[-1],
                    minus=lo[after].mean(),
                    plus=hi[after].mean(),
                    recovery=np.mean((lo - hi)[after]) / 0.5,
                )
            )
            print(n, mode, *(round(x, 3) for x in list(summary[-1].values())[2:]))
    save("blocks", blocks)
    save("stress", summary)


if __name__ == "__main__":
    generate()
