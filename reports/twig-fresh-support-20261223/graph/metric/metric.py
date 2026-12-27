"""Rescale a frozen shape with auxiliary stereo or accelerometer data. No GT inputs to estimation."""

from pathlib import Path
import sys, os, csv
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.integrate import cumulative_trapezoid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from replay import ROOT, setup, cases, align, rms, prior, curve, joint, solve
from support import integrate, support
from distribution import transverse_gt
from measure import reference

EXT = ROOT.parent / "twig-structure-20261223"


def save(name, rows):
    with open(HERE / (name + ".csv"), "w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def geometry(s, n):
    os.chdir(ROOT / s)
    a, m, i, j, ix, g, clock, gt = setup(n)
    with np.load(HERE.parent / "controls" / f"{s}-{n}-same_weight.npz") as data:
        q = data["q"]
        t = data["clock"]
        ref = data["gt"]
    if not np.array_equal(t, clock):
        use = np.isin(clock, t)
        index = np.cumsum(use) - 1
        keep = use[i] & use[j]
        m[m] = keep[ix]
        ix = (np.cumsum(keep) - 1)[ix[keep[ix]]]
        i, j = index[i[keep]], index[j[keep]]
        clock, gt, g = clock[use], gt[use], g[use]
    np.testing.assert_array_equal(clock, t)
    np.testing.assert_equal(ref, gt)
    assert float(a["offset"]) == (0 if n.startswith("spot") else 1.5)
    return a, m, i, j, ix, g, clock, gt, q


def auxiliary(a, q, g, clock, ds, main=False):
    K = a["K"]
    f = K[0, 0]
    c = K[:2, 2]
    B = float(a["fxB"])
    idx = np.full(len(a["time"]), -1, int)
    idx[np.searchsorted(a["time"], clock)] = np.arange(len(clock))
    P = a["points"]
    o = a["obs"]
    ids, t = o[:, :2].astype(int).T
    s = P[ids, 0].astype(int)
    use = (idx[s] >= 0) & (idx[t] >= 0) & (t - s <= 9) & ((P[ids, 4] > 0) == main)
    id0 = ids[use]
    i = idx[s[use]]
    j = idx[t[use]]
    ray = lambda v: np.c_[(v - c) / f, np.ones(len(v))]
    X = (g[j].inv() * g[i]).apply(ray(P[id0, 1:3]))
    y = ray(o[use, 2:4])
    v = g[j].inv().apply(q[i] - q[j])
    H = (v[:, :2] - v[:, 2:] * y[:, :2]) * f / B
    b = (y[:, :2] * X[:, 2:] - X[:, :2]) * f
    agg = lambda z: np.bincount(id0, weights=z, minlength=len(P))
    weight = np.ones(len(b))
    for _ in range(4):
        info = agg(weight * np.sum(H * H, 1))
        D = agg(weight * np.sum(H * b, 1)) / np.maximum(1e-10, info)
        err = np.linalg.norm(H * D[id0, None] - b, axis=1)
        weight = 1 / (1 + err**2)
    # D is the disparity implied by the frozen shape in its own scale.
    Z = X[:, 2] + v[:, 2] * D[id0] / B
    origin = np.flatnonzero(info > 0)
    track = np.r_[origin, id0]
    predicted = np.r_[D[origin], D[id0] / np.maximum(0.05, Z)]
    observed = np.r_[P[origin, 3] * B, ds[use]]
    end = np.r_[np.zeros(len(origin), bool), np.ones(len(id0), bool)]
    ok = (
        (info[track] >= 1)
        & (observed > 0)
        & (predicted > 0)
        & np.r_[np.ones(len(origin), bool), (Z > 0.2) & (err < 2)]
    )
    return predicted[ok], observed[ok], track[ok], end[ok]


def robust(x, y, track, affine=False):
    if len(x) < 20:
        return 1.0, 0.0, 0
    A = np.c_[x, np.ones(len(x))] if affine else x[:, None]
    mass = 1 / np.bincount(track)[track]
    theta = np.zeros(A.shape[1])
    theta[0] = 1.0
    for _ in range(15):
        w = mass / (1 + ((y - A.dot(theta)) / 0.5) ** 2)
        theta = np.linalg.lstsq(A * np.sqrt(w[:, None]), y * np.sqrt(w), rcond=None)[0]
    return 1 / theta[0], theta[-1] if affine else 0.0, len(np.unique(track))


def imu(a, q, clock, t, acc):
    # Integrate in the frame anchored at the first camera epoch. Lever arm points from IMU to camera.
    l = np.searchsorted(t, clock[0]) - 1
    r = np.searchsorted(t, clock[-1]) + 1
    assert l >= 0 and r <= len(t)
    times = np.unique(np.r_[t[l:r], clock])
    R = integrate(times, a["stamps"], a["rates"])
    origin = integrate(
        np.unique(np.r_[a["time"][0], times[0], clock[0]]), a["stamps"], a["rates"]
    )[-1]
    R = origin * R[times.searchsorted(clock[0])].inv() * R
    A = R.apply(np.stack([np.interp(times, t, col) for col in acc.T], 1))
    v = cumulative_trapezoid(A, times, axis=0, initial=0)
    rows = times.searchsorted(clock)
    p = cumulative_trapezoid(v, times, axis=0, initial=0)[rows] + R[rows].apply(
        a["T"][:3, 3]
    )
    # Vector combination with zero moments of degree 0..3 cancels position, velocity, gravity and linear acceleration drift.
    assert np.allclose(np.diff(clock), 0.12)
    k = 8
    dd = lambda z: z[2 * k :] + z[: -2 * k] - 2 * z[k:-k]
    M = np.c_[np.ones(len(q) - 2 * k), np.arange(len(q) - 2 * k)]
    remove = lambda z: z - M.dot(np.linalg.lstsq(M, z, rcond=None)[0])
    x = remove(dd(q))
    y = remove(dd(p))
    scale = np.sum(x * y) / np.sum(x * x)
    corr = np.sum(x * y) / np.linalg.norm(x) / np.linalg.norm(y)
    return scale, corr, rms(x)


def score(q, gt, clock):
    delta = align(q, gt) - gt
    x, y = np.where(abs(clock[:, None] - clock[None, :] - 2.04) < 0.001)
    z = delta + gt - gt.mean(0)
    return (
        rms(delta),
        rms(delta[x] - delta[y]),
        np.sum(z * (gt - gt.mean(0))) / np.sum(z * z),
    )


def run(case):
    s, n = case
    a, m, i, j, ix, g, clock, gt, q = geometry(s, n)
    with np.load(EXT / s / "samples" / (n + ".npz")) as data:
        ds = data["d"]
    np.testing.assert_array_equal(ds[a["ix"]], np.load("repeat/" + n + ".npz")["d"])
    with np.load(EXT / "observer" / "data" / ("klt-" + n + ".npz")) as data:
        t = data["stamps"]
        acc = data["acc"]
        idx = np.searchsorted(t.round(7), a["stamps"].round(7))
        np.testing.assert_allclose(t[idx], a["stamps"], atol=1.0e-7, rtol=0)
        np.testing.assert_allclose(data["rates"][idx], a["rates"], atol=1.0e-7)
    si, corr, exc = imu(a, q, clock, t, acc)
    modes = {
        "base": (1.0, 0.0, 0),
        "imu": (si, 0.0, 0),
        "imu_gate": (
            si if corr > 0.9 and exc > 0.1 and 0.8 < si < 1.2 else 1.0,
            0.0,
            0,
        ),
    }
    for main in (False, True):
        x, y, track, end = auxiliary(a, q, g, clock, ds, main)
        for key, mask in [
            ("all", x > 0),
            ("near", x > 4),
            ("birth", ~end),
            ("repeat", end),
        ]:
            if main and key not in ("all", "near"):
                continue
            for affine in [False, True]:
                modes[
                    ("main_" if main else "aux_") + key + ("_affine" if affine else "")
                ] = robust(x[mask], y[mask], track[mask], affine)
    rows = []
    for key, (factor, b, count) in modes.items():
        ape, rpe, scale = score(q * factor, gt, clock)
        rows.append(
            dict(
                series=s,
                route=n,
                platform="spot" if n.startswith("spot") else "car",
                mode=key,
                frames=len(q),
                offset=float(a["offset"]),
                factor=factor,
                bias=b,
                tracks=count,
                ape=ape,
                rpe=rpe,
                scale=scale,
                corr=corr,
                exc=exc,
            )
        )
    return rows


def compare(rows):
    for group in ("car", "spot", "m3ed"):
        part = [r for r in rows if group in (r["platform"], r["route"])]
        for mode in dict.fromkeys(r["mode"] for r in part):
            vals = [r for r in part if r["mode"] == mode]
            base = [r for r in part if r["mode"] == "base"]
            gain = np.array(
                [100 * (1 - r["ape"] / b["ape"]) for r, b in zip(vals, base)]
            )
            print(
                group,
                mode,
                len(vals),
                sum(gain > 1e-6),
                np.round(
                    [
                        np.median(gain),
                        min(gain),
                        max(gain),
                        np.median([r["factor"] for r in vals]),
                        np.median([r["bias"] for r in vals]),
                    ],
                    4,
                ),
            )


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(run, cases()), [])
    save("metric", rows)
    compare(rows)
