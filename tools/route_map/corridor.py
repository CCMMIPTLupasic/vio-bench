"""Exploratory cross-track corrections on FoMo Winter. Kept separate from normal feedback."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from tools.route_map.evaluate import get_align, sensor
from tools.route_map.fusion import qualified
from tools.route_map.score import metrics


def correct(tr, w, ref_ids, query_ids, h, ix, gain):
    ids = h[:, 1].astype(int)
    # First three accepted cross-season anchors. Align the winter odometry to the summer map.
    r = (Rotation.from_quat(h[:, 6:10]) * Rotation.from_quat(w[ids, 4:8]).inv()).mean()
    p = np.mean(h[:, 3:6] - r.apply(w[ids, 1:4]), axis=0)
    ref = tr[ref_ids, 1:4]
    q = r.apply(w[query_ids, 1:4]) + p
    d = []
    offset = np.zeros(3)
    for k, m in enumerate(ix):
        tangent = ref[min(m + 2, len(ref) - 1)] - ref[max(m - 2, 0)]
        norm = np.linalg.norm(tangent)
        diff = q[k] + offset - ref[m]
        if query_ids[k] > ids[-1] and np.linalg.norm(diff) < 4 and norm > 1e-6:
            tangent = tangent / norm
            offset -= gain * (diff - tangent * np.dot(tangent, diff))
        d.append(offset.copy())
    x = w.copy()
    x[:, 1:4] += r.inv().apply(
        np.array(d)[np.searchsorted(query_ids, np.arange(len(w)), side="right") - 1]
    )
    return x


def run():
    tr, _, l, R, b = get_align("summer")
    w, g, _, W, u = get_align("winter")
    a = np.load("summer_to_winter.npy")
    h = a[[qualified(t) for t in a]][:3]
    if len(h) < 3:
        raise ValueError("Insufficient cross-season constraints")
    ref = np.array([np.interp(h[:, 2], g[:, 0], v) for v in g[:, 1:4].T]).T
    residual = np.einsum("ni,ij->nj", sensor(h[:, 3:10], l), R) + b - ref
    i = np.load("summer_full.npz")["ids"]
    j = np.searchsorted(w[:, 0], np.load("search.npz")["u"])
    np.testing.assert_array_equal(w[j, 0], np.load("search.npz")["u"])
    ix = np.load("search.npz")["history"].argmin(1)
    results = dict(anchors=h[:, 1].tolist(), offsets=residual.tolist())
    for gain in [0, 0.02, 0.05, 0.1, 0.2]:
        x = correct(tr, w, i, j, h, ix, gain)
        results[str(gain)] = metrics(x, g, l, W, u)
    Path("corridor.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
