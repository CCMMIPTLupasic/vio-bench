"""Compare archived CT3 and LK translation errors against their common GPS."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

p = Path(__file__).resolve().parent / "results/terra-diagnosis"
r = Path(__file__).resolve().parent
sys.path.insert(0, str(r))
from anchor_replay import interpolate
from terra_transfer_score import ANTENNA_IN_CAMERA

gps = np.loadtxt(r / "results/other-lk/terrasentia-ct3/matched_position_eval.txt")


def analyze(name, poses, gps):
    t = poses[:, 0]
    gps = gps[(gps[:, 0] >= t[0]) & (gps[:, 0] <= t[-1])]
    tg = gps[:, 0]
    gt = gps[:, 4:]
    raw = interpolate(
        t,
        poses[:, 1:4] + Rotation.from_quat(poses[:, 4:8]).apply(ANTENNA_IN_CAMERA),
        tg,
    )
    x = raw - raw.mean(0)
    y = gt - gt.mean(0)
    u, _s, v = np.linalg.svd(x.T @ y)
    d = np.eye(3)
    d[2, 2] = np.linalg.det(u @ v)
    est = x @ (u @ d @ v) + gt.mean(0)
    err = est - gt
    print(
        name,
        len(gt),
        "full/xy/z",
        np.sqrt(np.mean(np.sum(err**2, axis=1))),
        np.sqrt(np.mean(np.sum(err[:, :2] ** 2, axis=1))),
        np.sqrt(np.mean(err[:, 2] ** 2)),
    )
    ns = np.arange(tg[0], tg[-1], 3)
    E = np.diff(interpolate(tg, est, ns), axis=0)
    G = np.diff(interpolate(tg, gt, ns), axis=0)
    length = lambda x: np.linalg.norm(x, axis=1)
    mask = length(G) > 0.5
    angle = np.degrees(
        np.arccos(
            np.clip(
                np.sum(E[mask] * G[mask], axis=1)
                / np.maximum(1e-8, length(E[mask]) * length(G[mask])),
                -1,
                1,
            )
        )
    )
    print(
        "3s speed ratio p10/50/90",
        np.quantile(length(E[mask]) / length(G[mask]), [0.1, 0.5, 0.9]),
        "direction angle",
        np.quantile(angle, [0.1, 0.5, 0.9]),
    )
    for i in range(0, len(ns) - 1, 10):
        sl = slice(i, min(i + 10, len(E)))
        print(
            int(ns[i] - tg[0]), np.round([length(G[sl]).sum(), length(E[sl]).sum()], 1)
        )
    return est, gt, tg


ct = np.loadtxt(r / "results/other-lk/terrasentia-ct3/traj_tum.txt")
lk = np.loadtxt(r / "results/other-lk/terrasentia-lk/traj_tum.txt")
analyze("ct3", ct, gps)
analyze("lk", lk, gps)
analyze("same CT3", ct, gps[(gps[:, 0] >= lk[0, 0]) & (gps[:, 0] <= lk[-1, 0])])
