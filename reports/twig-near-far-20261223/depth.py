"""Estimate disparity intercept from near/far groups within directed frame pairs."""

import numpy as np
from scipy.spatial.transform import Rotation
from tools.native_joint.motion_bias import integrate
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

ROUTES = ["m3ed", "klt-ponds", "klt-long", "klt-sand", "klt-city", "klt-m3ed"]
KINDS = ["split", "repeat", "matched"]
CASES = [
    "clean",
    "neg",
    "pos",
    "sm",
    "sp",
    "alongm",
    "alongp",
    "cross",
    "noise",
    "patch",
    "mix",
    "jump",
    "both",
    "mimic",
]
norm = lambda x: np.linalg.norm(x, axis=1)
dot = lambda x, y: np.einsum("ij,ij->i", x, y)


def sums(g, x, n):
    return np.bincount(g, x, minlength=n)


def median(g, x, n):
    counts = np.bincount(g, minlength=n)
    order = np.lexsort((x, g))
    return np.r_[x[order], np.nan][
        np.where(counts > 0, counts.cumsum() - 1 - counts // 2, -1)
    ]


def geometry(g, q, v, n):
    # Recover common camera translation direction from gyro-rotated rays.
    h = np.cross(q, v)
    outer = (h[:, :, None] * h[:, None, :]).reshape(-1, 9)
    base = 1 / np.maximum(0.01, norm(h)) ** 2
    w = base
    for _ in range(3):
        M = np.stack([sums(g, x * w, n) for x in outer.T], axis=1).reshape(n, 3, 3)
        ev, U = np.linalg.eigh(M)
        t = U[g, :, 0]
        b = np.cross(v, t)
        perp = norm(b)
        err = abs(dot(h, t)) / np.maximum(1e-6, perp)
        w = base / (1 + (err / 0.003) ** 2)
    a = dot(np.cross(q, t), b) / np.maximum(1.0e-10, dot(b, b))
    # a v = q + h t; h = ||translation|| / source depth.
    h = dot(a[:, None] * v - q, t)
    h *= np.sign(median(g, h, n)[g])
    good = (
        (perp > 0.16)
        & (err < 0.004)
        & (a > 0.4)
        & (a < 2.5)
        & (ev[g, 1] > 5 * ev[g, 0])
        & (ev[g, 1] > 0.8)
        & (h * perp > 0.008)
    )
    return a, h, good


def contrast(g, h, d, proxy, x, y, quality, n, match, jac):
    # Split by a separate stereo measurement or by the source measurement.
    near = proxy >= median(g, proxy, n)[g]
    ids = g * 2 + near
    # Limit influence of extreme depth or track outliers before comparing groups.
    h0 = median(g, h, n)[g]
    d0 = median(g, d, n)[g]
    r = d / d0 - h / h0
    w = 1 / (1 + (r / 0.22) ** 2)
    if match:
        # Exact balance in coarse image x,y and local cross-flow scatter strata.
        cell = (
            (x * 3 // 640).astype(int).clip(0, 2)
            + 3 * (y >= 200)
            + 6 * (quality > 0.25)
        )
        part = (g * 12 + cell) * 2
        C = sums(part + near, w, n * 24)
        w = w * C[part + ~near] / np.maximum(1e-10, C[part] + C[part + 1])
    W = sums(ids, w, 2 * n)
    eff = W**2 / np.maximum(1e-10, sums(ids, w * w, 2 * n))

    def avg(x):
        return (sums(ids, w * x, 2 * n) / np.maximum(W, 1.0e-10)).reshape(n, 2).T

    df, dn = avg(d)
    hf, hn = avg(h)
    # Solve h_far/(d_far - b) = h_near/(d_near - b).
    gap = hn - hf
    b = (df * hn - dn * hf) / np.maximum(gap, 1e-10)
    take = (gap > 0.25 * hf) & (dn > 1.2 * df) & (eff.reshape(n, 2).min(1) >= 5)
    L = gap / np.maximum(dn - df, 1e-10)
    jf, jn = avg(jac)
    # Derivative of apparent bias with respect to a common along-flow error is -Z.
    Z = (jf * hn - jn * hf) / np.maximum(gap, 1.0e-10) / np.maximum(L, 1.0e-10)
    return np.where(
        take[:, None],
        np.c_[
            b,
            L,
            hf / np.maximum(df, 1e-9),
            hn / np.maximum(dn, 1e-9),
            eff.reshape(n, 2).min(1),
            Z,
        ],
        np.nan,
    )


def load(n, limit=None):
    z = np.load("data/" + n + ".npz")
    if n == "m3ed":
        t = z["main_native"][:, 0]
        keys = z["keys"]
        cuts = z["cuts"]
        stereo = np.load("data/stereo.npz")
    else:
        t = z["init"][:, 0]
        cuts = np.r_[0, z["cut"]]
        keys = np.arange(len(cuts) - 1) * 2
        stereo = z
    N = min((len(t) - 1) // 2, limit or len(t))
    t = t[: 2 * N + 1]
    mask = z["stamps"] <= t[-1]
    R = integrate(t, z["stamps"][mask], z["rates"][mask]) * Rotation.from_matrix(
        z["T"][:3, :3]
    )
    start = np.repeat(keys, np.diff(cuts))
    keep = start + 2 < len(t)
    o = z["obs"][keep].astype(float)
    start = start[keep]
    s, j = o[:, :2].astype(int).T
    group = (start // 2) * 4 + 2 * np.minimum(s, j) + (s > j)
    K = z["K"]
    f = K[0, 0]
    pp = K[:2, 2]
    u = np.c_[(o[:, 2:4] - pp) / f, np.ones(len(o))]
    v = np.c_[(o[:, 4:6] - pp) / f, np.ones(len(o))]
    rel = (R[1:].inv() * R[:-1]).as_matrix()
    A = rel[start + np.minimum(s, j)]
    q = np.einsum(
        "nij,nj->ni", np.where((s < j)[:, None, None], A, A.transpose(0, 2, 1)), u
    )
    loc = np.load("features/" + n + ".npy", mmap_mode="r")[keep]
    quality = np.where(loc[:, 2] > 0, loc[:, 0], 1.0)
    return (
        group,
        q,
        v,
        4 * N,
        o[:, 6] * float(stereo["fb"]),
        stereo["target"][keep].astype(float),
        o[:, 2],
        o[:, 3],
        quality,
        f,
    )


def evaluate(data, case, geo=None):
    g, q, v, n, d, target, x, y, quality, f = data
    signal = np.zeros(len(d))
    if case in ("neg", "pos", "jump", "mix", "both"):
        signal = {"neg": -0.25, "pos": 0.25, "mix": 0.25, "both": 0.25}.get(
            case, 0.25 * np.where((g // 400) % 2, -1, 1)
        )
    scale = {"sm": 0.97, "sp": 1.03, "mix": 1.03}.get(case, 1.0)
    if case in ("alongm", "alongp", "cross", "noise", "patch", "both", "mimic"):
        uv = v[:, :2] - q[:, :2] / q[:, 2:]
        unit = uv / np.maximum(1.0e-8, norm(uv)[:, None])
        e = 0.3 * unit
        if case == "mimic":
            e = uv * f * (0.25 / d[:, None])
        if case == "alongm":
            e = -e
        if case == "cross":
            e = e[:, ::-1] * [1, -1]
        if case == "noise":
            e = np.random.default_rng(42).normal(0, 0.3, uv.shape)
        if case == "patch":
            e = unit * ((x < 320) & (y < 200))[:, None] * 1.5
        v = v.copy()
        v[:, :2] += e / f
        geo = None
    a, h, good = geometry(g, q, v, n) if geo is None else geo
    ds = d * scale + signal
    dt = a * (target * scale + signal)
    good = good & (target > 0) & (abs(ds - dt) < 1.5)
    mag = norm(v[:, :2] - q[:, :2] / q[:, 2:]) * f
    jac = h * a / np.maximum(q[:, 2] * mag, 1.0e-8)
    out = []
    for kind in KINDS:
        out.append(
            contrast(
                g[good],
                h[good],
                ds[good],
                (ds if kind == "split" else dt)[good],
                x[good],
                y[good],
                quality[good],
                n,
                kind == "matched",
                jac[good],
            )
        )
    # Within each pair, form two additional contrasts at different flow sensitivities.
    idx = g[good]
    lever = jac[good]
    parts = 2 * idx + (lever > median(idx, lever, n)[idx])
    groups = contrast(
        parts,
        h[good],
        ds[good],
        dt[good],
        x[good],
        y[good],
        quality[good],
        n * 2,
        False,
        lever,
    )
    out.extend([groups[::2], groups[1::2]])
    return np.stack(out, axis=1).reshape(-1, 4, len(KINDS) + 2, 6)


def run(n):
    data = load(n)
    geo = geometry(*data[:4])
    result = {case: evaluate(data, case, geo) for case in CASES}
    np.savez_compressed("votes/" + n, **result)
    b = result["clean"][:, :, :, 0]
    print(
        n, b.shape, np.isfinite(b).sum((0, 1)), np.nanmedian(b, axis=(0, 1)), flush=True
    )


if __name__ == "__main__":
    Path("votes").mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run, sys.argv[1:] or ROUTES))
