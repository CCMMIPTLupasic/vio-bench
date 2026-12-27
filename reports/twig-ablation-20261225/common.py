"""Paired CPU ablations. The sensor front end is frozen in all replays."""

import sys, csv, inspect, hashlib, os, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
from scipy.spatial.transform import Rotation
from matching import align, pairs
import cv2

root = Path(__file__).resolve().parent
src = (
    root / "observer"
    if (root / "observer").exists()
    else root.parent / "twig-velocity-20261217" / "observer"
)
sys.path.insert(0, str(src))
from walkthrough import check
from tools.native_joint.streaming import PoseStream, StreamTuning
from tools.native_joint.anchor_stream import Anchor
from tools.native_joint.horizon_scale import HorizonScale
from tools.native_joint.motion_bias import fit_bias
from tools.native_joint import velocity_window as vw

lock = check()
data = (
    root / "data"
    if (root / "data").exists()
    else root.parent / "twig-ablation-20261219" / "data"
)
out = root / "runs"
out.mkdir(exist_ok=True)
routes = "m3ed winter summer rosario park garden".split()


def read(n):
    if n not in routes:
        raise ValueError(n)
    if n in routes:
        with np.load(data / "records" / (n + ".npz")) as z:
            a = {k: z[k] for k in ("T", "K", "gt", "lever", "rates", "stamps", "acc")}
            a.update({k[5:]: z[k] for k in z if k.startswith("main_")})
            obs = z["obs"]
            a["obs"] = {
                k: obs[i:j] for k, i, j in zip(z["keys"], z["cuts"][:-1], z["cuts"][1:])
            }
        a["live"] = np.load(data / "frozen" / (n + "-main-observer.npz"))["p"]
    return a


def publish(a, y):
    anchor = Anchor()
    anchor.scale = HorizonScale()
    outrows = []
    k = 0
    for at, head in zip(a["at"], a["head"]):
        while k < len(y) and y[k, 0] <= at:
            anchor.update(a["native"][k], y[k])
            k += 2
        assert anchor.time == at
        outrows.append(anchor.apply(head[None])[0])
    return np.array(outrows)


def validate(p, ref):
    assert np.isfinite(p).all()
    np.testing.assert_array_equal(p[:, 0], ref[:, 0])
    pos = np.max(np.linalg.norm(p[:, 1:4] - ref[:, 1:4], axis=1))
    angle = (
        (Rotation.from_quat(p[:, 4:8]).inv() * Rotation.from_quat(ref[:, 4:8]))
        .magnitude()
        .max()
    )
    assert pos < 1e-6 and angle < 1e-6, (pos, angle)
    return pos, angle


def norm(x):
    return np.linalg.norm(x, axis=1)


def rms(x):
    return np.sqrt(np.mean(norm(x) ** 2))


def score(a, p):
    assert np.isfinite(p).all() and (np.diff(p[:, 0]) > 0).all()
    np.testing.assert_array_equal(p[:, 0], a["live"][:, 0])
    j, i = pairs(p[:, 0], a["gt"])
    gt = a["gt"][i, 1:4]
    x = p[j, 1:4] + Rotation.from_quat(p[j, 4:8]).apply(a["lever"])
    error = align(x, gt) - gt
    res = dict(
        poses=len(p), paired=len(j), ape=rms(error), p95=np.percentile(norm(error), 95)
    )
    t = p[j, 0] - p[j[0], 0]
    for h in (2, 10):
        k = t.searchsorted(t + h)
        s = np.flatnonzero(k < len(t))
        s = s[t[k[s]] - t[s] < h + 0.3]
        d = gt[k[s]] - gt[s]
        e = error[k[s]] - error[s]
        ok = norm(d) > 0.5
        v = d[ok] / norm(d[ok])[:, None]
        along = (e[ok] * v).sum(1)[:, None] * v
        res.update(
            {
                f"along{h}": rms(along),
                f"across{h}": rms(e[ok] - along),
                f"n{h}": int(ok.sum()),
            }
        )
    return res
