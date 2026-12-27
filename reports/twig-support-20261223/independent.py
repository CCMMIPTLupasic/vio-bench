"""Fit a local inverse-depth plane using only peers, never the main track."""

import numpy as np
from scipy.spatial import cKDTree
from winter import norm, save
from tree import camera


def plane(delta, d):
    A = np.c_[np.ones(len(d)), delta / 40]
    w = base = 1 / (1 + (norm(delta) / 40) ** 2)
    if np.linalg.cond(A) > 25:
        return np.nan
    for _ in range(5):
        theta = np.linalg.solve((A.T * w) @ A, (A.T * w) @ d)
        w = base / (1 + ((A @ theta - d) / 0.008) ** 2)
    return theta[0]


def check(n, source):
    a = np.load("inputs/" + n + ".npz")
    R, p = camera(a)
    K = a["K"]
    pp = K[:2, 2]
    f = np.diag(K)[:2]
    pts = a["points"]
    obs = a["obs"]
    i = pts[:, 0].astype(int)
    target = np.full((len(pts), 31, 2), np.nan)
    ids, j = obs[:, :2].astype(int).T
    target[ids, j - i[ids]] = obs[:, 2:4]
    ray = np.c_[(pts[:, 1:3] - pp) / f, np.ones(len(pts))]

    def pair(k):
        j = np.minimum(i + k, len(p) - 1)
        return (R[j].inv() * R[i]).apply(ray), R[j].inv().apply(p[i] - p[j])

    poses = np.load("inputs/" + n + "_poses.npz")
    from scipy.spatial.transform import Rotation

    rg, pg = R, p
    if source == "live":
        live = poses["live"]
        body = Rotation.from_quat(live[:, 4:])
        R = body * Rotation.from_matrix(a["T"][:3, :3])
        p = live[:, 1:4] + body.apply(a["T"][:3, 3])
    elif source == "klt":
        R = Rotation.from_quat(poses["rot"])
        p = poses["klt"]
    num = den = 0.0
    for k in (1, 2, 3):
        q, h = pair(k)
        A = h[:, :2] * f - h[:, 2:] * (target[:, k] - pp)
        b = q[:, 2:] * (target[:, k] - pp) - q[:, :2] * f
        num = num + np.sum(A * b, axis=1)
        den = den + np.sum(A * A, axis=1)
    early = num / np.maximum(den, 1.0e-10)
    own = pts[:, 3]
    pred = np.full((len(pts), 2), np.nan)
    for t in np.unique(i):
        here = np.flatnonzero(i == t)
        xy = pts[here, 1:3]
        nn = cKDTree(xy).query_ball_point(xy, 60)
        for k in np.flatnonzero(pts[here, 4] == 1):
            js = here[nn[k]]
            js = js[
                (js != here[k]) & (own[js] > 0) & (early[js] > 0.025) & (early[js] < 1)
            ]
            if len(js) < 5:
                continue
            delta = pts[js, 1:3] - xy[k]
            pred[here[k]] = [plane(delta, d[js]) for d in (own, early)]
    x, y = pts[:, 1:3].T
    road = (y >= 245) & (abs(x - 330) < 0.38 * (y - 195))
    R, p = rg, pg
    L = np.full(len(pts), np.nan)
    if n == "straight":
        z = np.load("inputs/lidar.npz")
        D = z["patch"].astype(float)
        stable = ((D > 0).sum(1) >= 5) & (
            D.max(1) < 1.1 * np.where(D > 0, D, np.inf).min(1)
        )
        L[z["ids"][stable]] = np.nanmedian(
            np.where(D[stable] > 0, D[stable], np.nan), axis=1
        )
    out = []
    for k in [5, 8]:
        q, h = pair(k)

        def err(d):
            r = q + h * d[:, None]
            return norm(r[:, :2] / np.maximum(0.001, r[:, 2:]) * f + pp - target[:, k])

        available = (
            road
            & (own > 0)
            & np.isfinite(target[:, k, 0])
            & (early > 0.025)
            & (early < 1)
        )
        for mode, mask in [
            ("neighbors", (pts[:, 4] == 1) & (pred > 0.025).all(1) & (pred < 1).all(1)),
            ("lidar", (L > 0.025) & (L < 1)),
        ]:
            use = mask & available
            if not use.any():
                continue
            row = dict(
                clip=n,
                source=source,
                mode=mode,
                age=k,
                N=use.sum(),
                own=np.median(err(own)[use]),
                early=np.median(err(early)[use]),
            )
            if mode == "neighbors":
                row.update(
                    plane_stereo=np.median(err(pred[:, 0])[use]),
                    plane_early=np.median(err(pred[:, 1])[use]),
                    win_plane=np.mean(err(pred[:, 1])[use] < err(own)[use]),
                )
            else:
                row.update(
                    lidar=np.median(err(L)[use]),
                    err_depth_st=np.median(abs(L[use] / own[use] - 1)),
                    err_depth_early=np.median(abs(L[use] / early[use] - 1)),
                )
            out.append(row)
    return out


if __name__ == "__main__":
    rows = [
        r
        for n in ("straight", "bend")
        for source in ("reference", "live", "klt")
        for r in check(n, source)
    ]
    for key in ("neighbors", "lidar"):
        save(key, [r for r in rows if r["mode"] == key])
