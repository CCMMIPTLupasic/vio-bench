"""Diagnostic splice of length and direction increments, always without scale alignment."""

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from validate_usage import matches

here = Path(__file__).parent


def splice(lengths, directions):
    delta = np.diff(directions, axis=0)
    n = np.linalg.norm(delta, axis=1)
    if np.min(n) < 1e-8:
        raise ValueError("Undefined step direction")
    steps = delta * (np.linalg.norm(np.diff(lengths, axis=0), axis=1) / n)[:, None]
    return np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])


def score(x, y):
    xc = x - x.mean(0)
    yc = y - y.mean(0)
    R, _ = Rotation.align_vectors(yc, xc)
    z = R.apply(xc)
    d = np.linalg.norm(z - yc, axis=1)
    delta = np.diff(z, axis=0)
    ref = np.diff(y, axis=0)
    r = np.linalg.norm(ref, axis=1)
    lengths = np.linalg.norm(delta, axis=1)
    return dict(
        ape=float(np.sqrt((d * d).mean())),
        total_m=float(lengths.sum()),
        gt_m=float(r.sum()),
        mean_step_bias=float((lengths - r).mean()),
        mae_step_m=float(np.abs(lengths - r).mean()),
    )


def load(source):
    traces = {}
    attitudes = {}
    with np.load(here.parents[2] / "vio-window-study-20261212/m3ed.npz") as z:
        gt = z["gt"]
        lever = z["lever"]
    master = None
    for filename in (here.parent / "measurements.zip", source):
        with zipfile.ZipFile(filename) as z:
            for path in z.namelist():
                if not path.endswith("live.txt") or "/m3ed-" not in path:
                    continue
                method = path.split("/")[1].split("-", 1)[1]
                if filename != source and method not in ("groups", "full"):
                    continue
                p = np.loadtxt(io.BytesIO(z.read(path)))
                j, i = matches(p[:, 0], gt[:, 0])
                if master is None:
                    master = i
                np.testing.assert_array_equal(master, i)
                assert len(i) == len(p) == 993
                attitudes[method] = Rotation.from_quat(p[j, 4:8]).as_matrix()
                traces[method] = p[j, 1:4] + Rotation.from_quat(p[j, 4:8]).apply(lever)
    return traces, attitudes, gt[master, 1:4], gt[master, 0], p[:, 0]


def split3(a, b, Ra, Rb, y):
    # Rebuild sensor steps using length, direction in the starting body, and body orientation.
    # Average contributions over all six replacement orders (Shapley decomposition).
    from itertools import permutations

    A, B = np.diff(a, axis=0), np.diff(b, axis=0)
    lengths = [np.linalg.norm(x, axis=1) for x in (A, B)]
    rotations = [Ra[:-1], Rb[:-1]]
    local = [
        np.einsum("nji,nj->ni", R, x / l[:, None])
        for R, x, l in zip(rotations, [A, B], lengths)
    ]
    costs = {}
    for i in range(8):
        v = (
            np.einsum("nij,nj->ni", rotations[(i >> 2) & 1], local[(i >> 1) & 1])
            * lengths[i & 1][:, None]
        )
        path = np.vstack([np.zeros(3), np.cumsum(v, axis=0)])
        if i in (0, 7):
            orig = a if i == 0 else b
            np.testing.assert_allclose(path, orig - orig[0], atol=1e-7)
        costs[i] = score(path, y)["ape"]
    delta = np.zeros(3)
    for order in permutations(range(3)):
        bits = 0
        for bit in order:
            new = bits | (1 << bit)
            delta[bit] += (costs[new] - costs[bits]) / 6
            bits = new
    np.testing.assert_allclose(delta.sum(), costs[7] - costs[0], atol=1e-8)
    return dict(ape=costs, length=delta[0], local_direction=delta[1], attitude=delta[2])


def run(source):
    traces, attitudes, ref, reference_times, times = load(source)
    base = traces["groups"]
    out = {}
    for stride in [1, 4, 8, 17]:
        # Compare the same temporal support, retaining both trajectory endpoints.
        idx = np.unique(np.r_[np.arange(0, len(base), stride), len(base) - 1])
        a = base[idx]
        y = ref[idx]
        out[str(stride)] = {}
        for name, trace in traces.items():
            b = trace[idx]
            series = {
                "base": a,
                "method": b,
                "only_length": splice(b, a),
                "only_direction": splice(a, b),
            }
            records = {k: score(v, y) for k, v in series.items()}
            np.testing.assert_allclose(splice(b, b), b - b[0], atol=1e-7)

            def value(k):
                return records[k]["ape"]

            records.update(
                length_delta=0.5
                * (
                    value("only_length")
                    - value("base")
                    + value("method")
                    - value("only_direction")
                ),
                direction_delta=0.5
                * (
                    value("only_direction")
                    - value("base")
                    + value("method")
                    - value("only_length")
                ),
                median_dt=float(np.median(np.diff(times[idx]))),
            )
            records["decomposition"] = split3(
                a, b, attitudes["groups"][idx], attitudes[name][idx], y
            )
            out[str(stride)][name] = records
            if name in ("full", "amplified", "pooled", "fresh"):
                print(
                    stride,
                    name,
                    *[round(value(k), 4) for k in series],
                    round(records["length_delta"], 4),
                    round(records["direction_delta"], 4),
                    *[
                        round(records["decomposition"][key], 4)
                        for key in ("length", "local_direction", "attitude")
                    ],
                )
    (here / "splice.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    run(here / sys.argv[1] if len(sys.argv) > 1 else here / "measured.zip")
