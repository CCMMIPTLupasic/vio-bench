"""Paired CPU stress study on exact saved CT3 prediction histories.

An independent local visual motion fit, not the online trajectory pipeline.
Three predictions of the same (query, target) arrive at fixed ages 1,3,5
after the target frame. The final coordinate is used in every estimator.
"""

import argparse
import hashlib
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from tools.native_joint.motion_groups import fit_groups
from tools.native_joint.short_window import (
    Pair,
    initial_pose,
    metric_points,
    skew_vectors,
    transform_left,
)

from .core import epipolar_error, project_jacobian, sensor_displacement
from .study import CASES, association, auc, reference, write_csv

MODES = ("l2", "student", "ct3", "groups", "spread", "full")
DELTAS = (1, 3, 5, 10, 20)
FRACTIONS = (0.05, 0.10, 0.25, 0.50)


def spread(xy, visible):
    n = visible.sum(0)
    centered = xy - (xy * visible[..., None]).sum(0) / np.maximum(n, 1)[:, None]
    return (
        np.einsum("tni,tnj,tn->nij", centered, centered, visible)
        / np.maximum(n - 1, 1)[:, None, None]
    )


def damage(xy, directions, count, px, kind):
    result = xy.copy()
    if not count:
        return result
    delta = directions[:count] * px
    if kind == "transient":
        result[-1, :count] += delta
    elif kind == "persistent":
        result[:, :count] += delta
    elif kind == "coherent":
        result[:, :count] += delta[0]
    elif kind == "drift":
        result[:, :count] += delta * np.linspace(0, 1, len(xy))[:, None, None]
    else:
        raise ValueError(kind)
    return result


def estimate(X, uv, K, seed, C, weights, robust, steps=7):
    """6-DoF retraction, fixed metric source depth, 1 px per endpoint."""
    pose = seed.copy()
    precision = np.linalg.inv(2 * np.eye(2) + C)

    def cost(sq):
        return weights @ (3 * np.log1p(sq / 4) if robust else 0.5 * sq)

    def project(p):
        Y = X @ p[:3, :3].T + p[:3, 3]
        px, J = project_jacobian(Y, np.zeros(3), K)
        e = px - uv
        sq = np.einsum("ni,nij,nj->n", e, precision, e)
        return Y, J, e, sq

    for _ in range(steps):
        Y, J, e, sq = project(pose)
        A = np.concatenate((J, -J @ skew_vectors(Y)), axis=2)
        w = weights * 6 / (4 + sq) if robust else weights
        B = A.transpose(0, 2, 1) @ (precision * w[:, None, None])
        H = (B @ A).sum(0)
        step = np.linalg.solve(
            H + np.diag(1e-7 * (1 + H.diagonal())), -np.einsum("nij,nj->i", B, e)
        )
        if np.linalg.norm(step) < 1.0e-7:
            break
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
            candidate = transform_left(pose, alpha * step)
            try:
                new = project(candidate)[-1]
            except ValueError:
                continue
            if cost(new) <= cost(sq):
                pose = candidate
                break
        else:
            break
    return pose


def read_case(root, archive, ds):
    cal, gt, lever = reference(root, ds)
    with np.load(root.parent / "vio-window-study-20261212" / (ds + ".npz")) as file:
        body_lever = file["lever"]
    T = np.array(cal["T_imu_rect"])
    lever = T[:3, :3].T @ (body_lever - T[:3, 3])
    cases, skipped, labels = [], [], []
    with zipfile.ZipFile(archive) as cache:
        manifest = hashlib.sha256(cache.read(ds + "/manifest.json")).hexdigest()
        for path in sorted((root / "inputs" / ds).glob("*.npz")):
            with np.load(path) as z:
                m = json.loads(z["metadata_json"].item())
                k = m["seed_span_first"]
                assert m["source_hashes"]["cache_manifest"] == manifest
                assert np.allclose(m["T_body_camera"], T)
                K = z["intrinsics"]
                f, ids = z["obs_frame"], z["point_ids"]
                q = np.flatnonzero(z["is_query"].astype(bool) & (f == 0))
                xy = z["uv"]
                times = z["timestamps_s"][[0, 4]]
                b = np.flatnonzero((f == 4) & (ids // 100 == k))
                keys, a, j = np.intersect1d(ids[q], ids[b], return_indices=True)
                a = q[a]
                b = b[j]
                assert len(keys) == len(b)
                tr = []
                vis = []
                for off in (6, 8, 10):
                    name = f"{ds}/frame_{k + off:06d}.npz"
                    with np.load(io.BytesIO(cache.read(name))) as raw:
                        Q = raw["queries"][0]
                        start = k + off - raw["tracks"].shape[1]
                        ix = np.flatnonzero(Q[:, 0] == k - start)[keys % 100]
                        assert np.array_equal(Q[ix, 1:], xy[a])
                        tr.append(raw["tracks"][0, k + 4 - start, ix].astype(float))
                        vis.append(raw["visibility"][0, k + 4 - start, ix] > 0.5)
                        confidence = raw["confidence"][0, k + 4 - start, ix]
                tr, vis = np.array(tr), np.array(vis)
                # Legacy exports kept a formerly visible coordinate if the final
                # revision went invisible. Use the actual newest CT3 status instead.
                active = vis[-1]
                a, b, keys = a[active], b[active], keys[active]
                tr, vis, confidence = tr[:, active], vis[:, active], confidence[active]
                assert np.array_equal(xy[b], tr[-1]) and vis[-1].all()
                assert np.array_equal(z["confidence"][b], confidence)
                if ds == "m3ed" and gt[0, 0] <= times[0] and times[-1] < gt[-1, 0]:
                    R = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:8]))(
                        times
                    ).as_matrix()
                    G = np.tile(np.eye(4), (2, 1, 1))
                    G[:, :3, :3] = R
                    G[:, :3, 3] = association(gt, times, max_gap=0.3)
                    rel = np.linalg.inv(G[1] @ T) @ (G[0] @ T)
                    if np.linalg.norm(rel[:3, 3]) >= 0.02:
                        inv = np.linalg.inv(K)
                        F = (
                            inv.T
                            @ skew_vectors(rel[None, :3, 3])[0]
                            @ rel[:3, :3]
                            @ inv
                        )
                        err = epipolar_error(xy[a], tr[-1], F)
                        score = np.trace(spread(tr, vis), axis1=1, axis2=2)
                        for i in np.flatnonzero((vis.sum(0) > 1) & np.isfinite(err)):
                            labels.append(
                                {
                                    "packet": k,
                                    "id": int(keys[i]),
                                    "error": err[i],
                                    "spread": score[i],
                                    "ct3": 1 - confidence[i],
                                }
                            )
                mask = (z["rho"][a] > 0) & (z["rho_precision"][a] > 0)
                if mask.sum() < 12:
                    skipped.append((k, "support", int(mask.sum())))
                    continue
                try:
                    gtpos = association(gt, times)
                except ValueError:
                    skipped.append((k, "GT", int(mask.sum())))
                    continue
                ix = a[mask]
                cases.append(
                    {
                        "ds": ds,
                        "k": k,
                        "K": K,
                        "shape": (cal["width"], cal["height"]),
                        "source": xy[ix],
                        "rho": z["rho"][ix],
                        "P": z["rho_precision"][ix],
                        "xy": tr[:, mask],
                        "visible": vis[:, mask],
                        "ct": confidence[mask],
                        "lever": lever,
                        "truth": np.linalg.norm(gtpos[0] - gtpos[1]),
                    }
                )
    return cases, skipped, labels


def run_case(d):
    cv2.setNumThreads(1)
    rng = np.random.default_rng(20261215 + 1000 * CASES.index(d["ds"]) + d["k"])
    n = len(d["rho"])
    # Sort only for injecting errors. Original PnP and fit order stay fixed.
    order = rng.permutation(n)
    undo = np.argsort(order)
    phi = rng.uniform(-np.pi, np.pi, n)
    directions = np.stack((np.cos(phi), np.sin(phi)), axis=1)
    K = d["K"]
    rows = []
    grid = [("clean", 0, 0)] + [
        (kind, p, f)
        for kind in ("transient", "persistent", "coherent", "drift")
        for p in DELTAS
        for f in FRACTIONS
    ]
    for kind, p, f in grid:
        count = max(1, round(n * f)) if f else 0
        tr = damage(d["xy"][:, order], directions, count, p, kind)[:, undo]
        C = spread(tr, d["visible"])
        pair = Pair(
            d["source"], tr[-1], d["rho"], d["P"], np.empty((0, 3)), np.empty(0), 1.0
        )
        seed, ok = initial_pose(pair, K)
        row = {
            "ds": d["ds"],
            "k": d["k"],
            "n": n,
            "kind": kind,
            "px": p,
            "fraction": f,
            "changed": count,
            "multi": int((d["visible"].sum(0) >= 2).sum()),
            "pnp": int(ok),
            "truth": d["truth"],
            "split": 0,
        }
        for key in MODES:
            row[key] = np.nan
        if ok:
            X = metric_points(pair, K)
            group, _, split = fit_groups(pair, K, *d["shape"])
            row["split"] = int(split)
            ones = np.ones(n)
            if not split:
                group = ones
            for key in MODES:
                if not split and key in ("groups", "full"):
                    row[key] = row["student" if key == "groups" else "spread"]
                    continue
                add = C if key in ("spread", "full") else np.zeros_like(C)
                weights = (
                    group
                    if key in ("groups", "full")
                    else d["ct"]
                    if key == "ct3"
                    else ones
                )
                pose = estimate(X, tr[-1], K, seed, add, weights, key != "l2")
                motion = sensor_displacement(pose[:3, :3], pose[:3, 3], d["lever"])
                row[key] = abs(motion - d["truth"])
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    a = parser.parse_args()
    saved = a.reports / "vio-gpu-session-20261211"
    cases = []
    skips = {}
    labels = []
    for ds in CASES:
        data, skips[ds], extra = read_case(saved, a.out / "revisions.zip", ds)
        cases += data
        labels += extra
        print(ds, len(data), len(skips[ds]), flush=True)
    write_csv(a.out / "ranking.csv", labels)
    print(
        "ranking",
        len(labels),
        {
            k: auc([x[k] for x in labels], [x["error"] > 3 for x in labels])
            for k in ("spread", "ct3")
        },
        flush=True,
    )
    (a.out / "skips.json").write_text(json.dumps(skips))
    with ProcessPoolExecutor(a.workers) as pool:
        rows = []
        for i, r in enumerate(pool.map(run_case, cases)):
            rows.extend(r)
            if i % 20 == 0:
                print("done", i, flush=True)
    write_csv(a.out / "stress.csv", rows)
    print("rows", len(rows), flush=True)


if __name__ == "__main__":
    main()
