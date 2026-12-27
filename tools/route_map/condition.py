"""Estimate local conditioning of a PnP solution, with the landmark map held fixed."""

import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.evaluate import get_align, matched, rmse, sensor
from tools.route_map.fusion import qualified
from tools.route_map.localizer import Localizer
from tools.route_map.track import Tracking


def uncertainty(points, R, c, K, err):
    """Worst-axis camera-centre and orientation sigma, assuming 1 px minimum image noise."""
    p = np.einsum("ni,ij->nj", points - c, R)
    if len(p) < 6 or np.any(p[:, 2] <= 0):
        return np.inf, np.inf
    _, jac = cv2.projectPoints(p, np.zeros(3), np.zeros(3), K, None)
    J = jac[:, :6]
    _, s, V = np.linalg.svd(J, full_matrices=False)
    if s[-1] < 1e-8 * s[0]:
        return np.inf, np.inf
    sd = max(1.0, np.median(err) / np.sqrt(2 * np.log(2)))
    delta = V.T * (sd / s)
    return np.linalg.norm(delta[3:], 2), np.rad2deg(np.linalg.norm(delta[:3], 2))


def replay():
    model = Localizer("park_portable.npz")
    tracker = Tracking(model, diagnostic=uncertainty)
    z = np.load("tail.npz")
    data = []
    with ZipFile("park_images.zip") as original, ZipFile("tail_images.zip") as extra:
        have = set(original.namelist())
        for row in z["out"]:
            i = int(row[1])
            file = str(i) + ".jpg"
            a = original if file in have else extra
            im = cv2.imdecode(np.frombuffer(a.read(file), "B"), 0)
            cv2.setRNGSeed(i)
            tracker.step(im, z[str(i)] if qualified(row) else None)
            data.append(np.r_[row[2], tracker.report])
    np.save("condition.npy", data)


def evaluate():
    tr, gt, l, R, b = get_align("park")
    data = np.load("condition.npy")
    ids, y = matched(gt[gt[:, 0] >= data[0, 0]], data[:, 0])
    valid = (data[:, 8] >= 12) & (data[:, 9] >= 2)
    result = {}
    for name, keep in [
        ("spread25", data[:, 10] >= 25),
        ("spread12", data[:, 10] >= 12),
        ("uncertainty", (data[:, 11] < 0.20) & (data[:, 12] < 2)),
        ("ungated", valid),
    ]:
        keep = keep & valid
        if name == "spread25":
            np.testing.assert_array_equal(
                keep, np.isfinite(np.load("trk.npz")["1"][:, 1])
            )
        mask = keep[ids]
        x = sensor(data[ids[mask], 1:], l)
        e = np.linalg.norm(np.einsum("ni,ij->nj", x, R) + b - y[mask], axis=1)
        result[name] = dict(
            count=int(keep.sum()),
            paired=len(x),
            rmse=rmse(e),
            p95=np.percentile(e, 95),
            worst=max(e),
            gap=np.diff(np.r_[data[0, 0], data[keep, 0], data[-1, 0]]).max(),
        )
    Path("condition.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    replay()
    evaluate()
