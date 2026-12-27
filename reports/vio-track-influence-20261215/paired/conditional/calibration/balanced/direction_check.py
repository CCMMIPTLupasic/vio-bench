"""Diagnostic only. Propagate a small recent direction correction over the open end of the graph."""

from replay_cpu import load, routes, evaluate, Rotation
from published import TiltStream, HorizonScale
import numpy as np
import csv


def unit(v):
    return v / np.maximum(1.0e-8, np.linalg.norm(v, axis=1, keepdims=True))


def compare(n):
    a = load(n)
    tilt = TiltStream(a["stamps"], a["acc"], speed_mps=3.0, reference_tau_s=15.0)
    raw = a["raw"]
    x = a["native"][::2]
    y = np.array([tilt.advance(r) for r in raw])[::2]
    t = x[:, 0]
    scale = HorizonScale()
    gain = np.array([scale.update(r[0], r[1:4], s[1:4]) for r, s in zip(x, y)])
    mask = np.isfinite(a["at"])
    idx = t.searchsorted(a["at"][mask])
    np.testing.assert_array_equal(t[idx], a["at"][mask])
    d = Rotation.from_quat(y[:, 4:]) * Rotation.from_quat(x[:, 4:]).inv()
    out = a["head"].copy()
    out[mask, 4:] = (d[idx] * Rotation.from_quat(out[mask, 4:])).as_quat()
    step = gain[idx, None] * d[idx].apply(out[mask, 1:4] - x[idx, 1:4])

    def test(rot):
        out[mask, 1:4] = y[idx, 1:4] + Rotation.from_rotvec(rot[idx]).apply(step)
        return evaluate(a, out)

    yield "combined", *test(np.zeros_like(x[:, 1:4]))
    for window in (1, 3, 5):
        h = np.maximum(0, t.searchsorted(t - window, side="right") - 1)
        orig = d.apply(x[:, 1:4] - x[h, 1:4])
        target = y[:, 1:4] - y[h, 1:4]
        rv = np.cross(unit(orig), unit(target))
        length = np.linalg.norm(orig, axis=1)
        weight = length**2 / (length**2 + 1.0)
        rv *= (
            weight
            * np.minimum(1.0, 0.04 / np.maximum(np.linalg.norm(rv, axis=1), 1.0e-8))
        )[:, None]
        for beta in (0.5, 1.0):
            yield f"dir_{window}s_{beta}", *test(rv * beta)


if __name__ == "__main__":
    rows = []
    for n in routes:
        r = list(compare(n))
        print(n, *[f"{b:.4f}" for _, b, _ in r], flush=True)
        rows.extend([[n, *v] for v in r])
    with open("direction.csv", "w") as f:
        csv.writer(f).writerows([["ds", "variant", "APE", "length_2s_mae"], *rows])
