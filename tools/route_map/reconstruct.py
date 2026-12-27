"""Triangulation in a metric TWIG-VIO reference frame. Query images never modify the map."""

import sys
from collections import defaultdict
from time import perf_counter

import cv2
import numpy as np
from tools.route_map.mapper import camera_to_body, frames_to_camera, pose_estimate, rays
from tools.route_map.run import inputs


def multiview(uv, K, R, c, edges, ratio=0.78, parallax=10.0, minobs=2):
    # For every observed source ray, solve A*rho=b in pixels in each other camera.
    all_rows = defaultdict(list)
    for (i, j), q in edges.items():
        a, b = q[q[:, 3] < ratio, :2].astype(int).T
        for s, t, src, dst in [(i, j, a, b), (j, i, b, a)]:
            if len(src) == 0:
                continue
            base = R[t].T @ (c[s] - c[t])
            y = rays(uv[t][dst], K)[:, :2]
            x = np.einsum("ij,nj->ni", R[t].T @ R[s], rays(uv[s][src], K))
            A = (base[:2] - y * base[2]) * K.diagonal()[:2]
            B = (y * x[:, 2:] - x[:, :2]) * K.diagonal()[:2]
            aa = (A * A).sum(1)
            rho = (A * B).sum(1) / np.maximum(aa, 1e-8)
            scale = x[:, 2] + rho * base[2]
            valid = (rho > 1 / 45) & (rho < 2.5) & (scale > 0.4) & (scale < 2.5)
            delta = np.linalg.norm(A * rho[:, None] - B, axis=1)
            valid &= (delta < 2.5 * scale) & (np.linalg.norm(B, axis=1) > parallax)
            if valid.any():
                all_rows[s].append(
                    np.c_[
                        src[valid],
                        rho[valid],
                        np.sqrt(aa[valid]) / scale[valid],
                        np.full(valid.sum(), t),
                    ]
                )
    result = []
    for i, k in enumerate(uv):
        z = np.zeros((len(k), 3))
        if i in all_rows:
            rows = np.concatenate(all_rows[i])
            ids = rows[:, 0].astype(int)
            # At most one match from each reference image for each landmark.
            _, u = np.unique(ids * len(uv) + rows[:, 3], return_index=True)
            rows = rows[u]
            ids = ids[u]
            group = np.split(rows, np.flatnonzero(np.diff(ids)) + 1)
            for g in group:
                if len(g) < minobs:
                    continue
                h = g[:, 1]
                w = g[:, 2]
                support = np.abs(h[:, None] - h[None, :]) * w[None, :] < 2.5
                sel = support[np.argmax(support.sum(1))]
                if sel.sum() < minobs:
                    continue
                m = np.average(h[sel], weights=w[sel] ** 2)
                if m * w[sel].max() < parallax:
                    continue
                z[int(g[0, 0])] = m, sel.sum(), m * w[sel].max()
        result.append(z)
    return result


def landmark_map(uv, K, R, C, depth, mode):
    points = []
    valid = []
    label = []
    for j in range(len(C)):
        src = depth[j][:, 0]
        measured = uv[j][:, 2]
        rho = {"stereo": measured, "tri": src, "mix": np.where(src > 0, src, measured)}[
            mode
        ]
        ok = (rho > 0) & np.isfinite(rho)
        p = np.full((len(rho), 3), np.nan)
        p[ok] = np.einsum("ij,nj->ni", R[j], rays(uv[j][ok], K) / rho[ok, None]) + C[j]
        points.append(p)
        valid.append(ok)
        label.append(np.where(ok, (src > 0).astype(int) + 1, 0))
    return points, valid, label


def query(K, T, q, links, points, valid, C, ratio=0.8, top=6):
    rows = []
    for i, link in links[:top]:
        sel = link[link[:, 3] < ratio]
        sel = sel[valid[i][sel[:, 1].astype(int)]]
        if len(sel):
            rows.append(np.c_[sel, np.full(len(sel), i)])
    if not rows:
        return None
    h = np.vstack(rows)
    h = h[np.argsort(h[:, 2])]
    _, take = np.unique(h[:, 0], return_index=True)
    h = h[take]
    a, b, i = h[:, [0, 1, 4]].astype(int).T
    if len(a) < 8:
        return None
    x = np.array([points[j][k] for j, k in zip(i, b)])
    u = np.ascontiguousarray(q[a, :2], float)
    solution = pose_estimate(x, u, K)
    if solution is None:
        return None
    Rh, p, keep, err = solution
    ref = i[keep]
    spread = np.sqrt(max(0, np.linalg.eigvalsh(np.cov(u[keep].T))[0]))
    return dict(
        body=camera_to_body(Rh, p, T),
        n=len(keep),
        ratio=len(keep) / len(a),
        spread=spread,
        res=float(np.median(err)),
        nref=len(set(ref)),
        ref=int(np.bincount(ref).argmax()),
        base=np.median(np.linalg.norm(C[ref] - p, axis=1)),
        pairs=h[keep],
    )


def compute(name):
    cv2.setNumThreads(1)
    K, T, tr, ts, idx, _, _ = inputs(name)
    z = np.load(name + "_sift.npz")
    uv = np.split(z["rows"], z["cuts"][1:-1])
    ed = np.load(name + "_edges.npz")
    m = int(ed["m"])
    assert m == np.sum(idx < 0.4 * len(tr))
    R, C = frames_to_camera(tr[idx[:m]], T)
    data = {}

    for (i, j), pairs in zip(ed["edges"], np.split(ed["pairs"], ed["cuts"][1:-1])):
        assert i < j < m
        data[i, j] = pairs
    t = perf_counter()
    depth = multiview(uv[:m], K, R, C, data)
    print(
        name,
        "tri",
        round(perf_counter() - t, 2),
        np.sum(np.concatenate(depth)[:, 0] > 0),
        flush=True,
    )
    land, _, label = landmark_map(uv[:m], K, R, C, depth, "mix")
    np.savez(
        name + "_map.npz",
        xyz=np.vstack(land),
        label=np.concatenate(label),
        depth=np.vstack(depth),
        m=m,
    )


if __name__ == "__main__":
    compute(sys.argv[1])
