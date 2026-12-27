"""Translation-only conditional fit after a common group-weighted 6DoF proposal."""

import io
import json
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation
from local_probe import (
    CASES,
    Pair,
    estimate,
    fit_groups,
    here,
    initial_pose,
    metric_points,
    read_case,
    sensor_displacement,
    spread,
    write_csv,
)

from tools.track_influence.core import project_jacobian
from tools.track_influence.trajectories import errors


def refine(X, uv, K, motion, C, weights, steps=7):
    points = X @ motion[:3, :3].T
    t = motion[:3, 3].copy()
    precision = np.linalg.inv(2 * np.eye(2) + C)

    def evaluate(t):
        projected, J = project_jacobian(points, t, K)
        e = projected - uv
        sq = np.einsum("ni,nij,nj->n", e, precision, e)
        return weights @ (3 * np.log1p(sq / 4)), J, e, sq

    for _ in range(steps):
        cost, J, e, sq = evaluate(t)
        A = J.transpose(0, 2, 1) @ precision * (6 * weights / (4 + sq))[:, None, None]
        H = (A @ J).sum(0)
        dt = np.linalg.solve(
            H + np.diag(1e-7 * (1 + H.diagonal())), -np.einsum("nij,nj->i", A, e)
        )
        if np.linalg.norm(dt) < 1e-7:
            break
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
            try:
                new = evaluate(t + alpha * dt)[0]
            except ValueError:
                continue
            if new <= cost:
                t += alpha * dt
                break
        else:
            break
    T = motion.copy()
    T[:3, 3] = t
    return T


def local():
    rows = []
    for ds in CASES:
        cases, _, _ = read_case(
            here.parents[2] / "vio-gpu-session-20261211",
            here.parent / "revisions.zip",
            ds,
        )
        for d in cases:
            uv = d["xy"][-1]
            K = d["K"]
            pair = Pair(
                d["source"], uv, d["rho"], d["P"], np.empty((0, 3)), np.empty(0), 1.0
            )
            start, ok = initial_pose(pair, K)
            if not ok:
                continue
            X = metric_points(pair, K)
            w, _, split = fit_groups(pair, K, *d["shape"])
            if not split:
                w = np.ones(len(X))
            C = spread(d["xy"], d["visible"])
            I = np.zeros_like(C)
            base = estimate(X, uv, K, start, I, w, True)
            baseline = refine(X, uv, K, base, I, w)
            treatment = refine(X, uv, K, base, C, w)
            full = estimate(X, uv, K, start, C, w, True)
            row = dict(ds=ds, k=d["k"])
            for n, T in [
                ("base", base),
                ("control", baseline),
                ("conditional", treatment),
                ("full", full),
            ]:
                row[n] = 1000 * abs(
                    sensor_displacement(T[:3, :3], T[:3, 3], d["lever"]) - d["truth"]
                )
            rows.append(row)
    write_csv(here / "conditional.csv", rows)
    assert len(rows) == 152
    rng = np.random.default_rng(20261215)
    out = {}
    for ds in CASES:
        x = np.array(
            [
                [r[k] for k in ("base", "control", "conditional", "full")]
                for r in rows
                if r["ds"] == ds
            ]
        )
        diff = x[:, 2] - x[:, 1]
        boot = diff[rng.integers(len(x), size=(4000, len(x)))].mean(axis=1)
        out[ds] = dict(
            n=len(x),
            control=float(x[:, 1].mean()),
            conditional=float(x[:, 2].mean()),
            delta=float(diff.mean()),
            bootstrap=np.percentile(boot, [2.5, 97.5]).tolist(),
        )
    print("fixed rotation", out)
    return out


def combine(base, other, mode):
    """Uses two already estimated body streams only. Never uses the lever or GT."""
    np.testing.assert_array_equal(base[:, 0], other[:, 0])
    arm = base.copy()
    d = np.diff(other[:, 1:4], axis=0)
    if mode == "length":
        original = np.diff(base[:, 1:4], axis=0)
        n = np.linalg.norm(original, axis=1)
        assert np.min(n) > 1e-10
        delta = original * (np.linalg.norm(d, axis=1) / n)[:, None]
    elif mode == "body":
        local = Rotation.from_quat(other[:-1, 4:8]).inv().apply(d)
        delta = Rotation.from_quat(base[:-1, 4:8]).apply(local)
    else:
        raise ValueError(mode)
    arm[1:, 1:4] = base[0, 1:4] + np.cumsum(delta, axis=0)
    return arm


def streams(source):
    raw = {}
    for filename in (here.parent / "measurements.zip", source):
        with zipfile.ZipFile(filename) as z:
            for path in z.namelist():
                if not path.endswith("live.txt"):
                    continue
                ds, mode = path.split("/")[1].split("-", 1)
                if filename != source and mode not in ("groups", "full"):
                    continue
                raw[ds, mode] = np.loadtxt(io.BytesIO(z.read(path)))[:, :8]
    out = {}
    for ds in CASES:
        base = raw[ds, "groups"]
        with np.load(
            here.parents[2] / "vio-window-study-20261212" / (ds + ".npz")
        ) as z:
            gt, lever = z["gt"], z["lever"]
        out[ds] = {}
        for (case, name), other in raw.items():
            if case != ds:
                continue
            variants = {
                "original": other,
                "length": combine(base, other, "length"),
                "body": combine(base, other, "body"),
            }
            if name == "groups":
                for p in variants.values():
                    np.testing.assert_allclose(p, base, atol=1e-7)
            out[ds][name] = {
                k: errors(p, gt, lever)["ape_m"] for k, p in variants.items()
            }
        print(ds, round(out[ds]["groups"]["original"], 5), out[ds]["full"])
    return out


if __name__ == "__main__":
    import sys

    res = dict(
        fixed_rotation=local(),
        combination=streams(
            here / (sys.argv[1] if len(sys.argv) > 1 else "measured.zip")
        ),
    )
    (here / "stabilized.json").write_text(json.dumps(res, indent=2, allow_nan=False))
