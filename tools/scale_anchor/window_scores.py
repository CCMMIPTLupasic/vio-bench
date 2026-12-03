"""Score previously generated M3ED relative poses. Only this program loads GT."""

import argparse
import csv
import json
from pathlib import Path
import h5py
import numpy as np
from anchor_replay import (
    Anchor,
    calibrate_stereo,
    interpolate,
    readanchors,
    replay,
    rigid_rmse,
)


def load_truth(path, T_P_body):
    with h5py.File(path) as f:
        time = f["ts"][:] * 1e-6
        pose = np.linalg.inv(f["Cn_T_C0"][:]) @ T_P_body
    return time, pose[:, :3, 3]


def integrate(T, gyro_rot, T_C_I):
    """Return measured body positions and a mask. Hold world velocity on missing steps for proxy replay only."""
    pose = np.eye(4)
    positions = [(pose @ T_C_I)[:3, 3]]
    valid = np.isfinite(T).all(axis=(1, 2))
    last_delta = np.zeros(3)
    for k, dT in enumerate(T):
        if valid[k]:
            last_delta = pose[:3, :3] @ dT[:3, 3]
            pose = pose @ dT
        else:
            pose[:3, 3] += last_delta
            if np.isfinite(gyro_rot[k]).all():
                pose[:3, :3] = pose[:3, :3] @ gyro_rot[k]
        positions.append((pose @ T_C_I)[:3, 3])
    return np.array(positions), valid


def metrics(rows, fold):
    rows = [
        r
        for r in rows
        if (
            fold == "all"
            or (fold == "late" and r["a"] >= 60)
            or (fold == "early" and r["b"] <= 60)
        )
    ]
    moving = [r for r in rows if r["gt"] > 1]
    valid = [r for r in moving if r["valid"]]
    stat = dict(n=len(valid), possible=len(moving))
    if valid:
        gt = np.array([r["gt"] for r in valid])
        est = np.array([r["est"] for r in valid])
        eps = np.abs(est / gt - 1)
        stat.update(
            median_abs_pct=float(100 * np.median(eps)),
            p90_abs_pct=float(100 * np.percentile(eps, 90)),
            median_ratio=float(np.median(est / gt)),
            sum_ratio=float(est.sum() / gt.sum()),
        )
    return stat


def lengths(ts, xyz, valid, anchors, gt_t, gt_xyz):
    rows = []
    for win in anchors:
        a, b = win.start, win.end
        if a < max(ts[0], gt_t[0]) or b > min(ts[-1], gt_t[-1]):
            continue
        left = np.searchsorted(ts, a + 1e-8, side="right") - 1
        right = np.searchsorted(ts, b - 1e-8, side="left")
        measured = np.linalg.norm(np.diff(interpolate(ts, xyz, [a, b]), axis=0)[0])
        ref = np.linalg.norm(np.diff(interpolate(gt_t, gt_xyz, [a, b]), axis=0)[0])
        rows.append(
            dict(a=a, b=b, gt=ref, est=measured, valid=bool(valid[left:right].all()))
        )
    return rows


def evaluate(npz, ground, arch, out):
    data = np.load(npz)
    ts = data["stamps"]
    methods = list(data["methods"])
    T_C_I = data["T_C_I"]
    gt_t, gt_xyz = load_truth(ground, data["T_P_C"] @ T_C_I)
    anchors = readanchors(arch)
    ok = (gt_t >= max(ts[0], 4.08)) & (gt_t <= ts[-1])
    gtime = gt_t[ok]
    gxyz = gt_xyz[ok]
    result = {}
    all_rows = []
    paths = {}
    all_providers = {}
    for m, name in enumerate(methods):
        xyz, valid = integrate(data["T"][:, m], data["gyro_rot"], T_C_I)
        paths[name] = (xyz, valid)
        rows = lengths(ts, xyz, valid, anchors, gt_t, gt_xyz)
        all_providers[name] = [
            Anchor(r["a"], r["b"], r["est"], r["b"]) for r in rows if r["valid"]
        ]
        all_rows.extend([dict(method=name, **r) for r in rows])
        miss = np.flatnonzero(~valid)
        longest = max(
            (len(g) for g in np.split(miss, np.where(np.diff(miss) > 1)[0] + 1)),
            default=0,
        )
        est = interpolate(ts, xyz, gtime)
        result[name] = dict(
            steps=int(valid.sum()),
            total_steps=len(valid),
            max_missing_run=longest,
            scored_gt=len(gtime),
            fixes=int(np.median(data["counts"][:, m])),
            proxy_APE=rigid_rmse(est, gxyz),
            **{fold: metrics(rows, fold) for fold in ("early", "late", "all")},
        )
    frecords = []
    for a in anchors:
        if a.start < gt_t[0] or a.end > gt_t[-1]:
            continue
        ref = np.linalg.norm(
            np.diff(interpolate(gt_t, gt_xyz, [a.start, a.end]), axis=0)[0]
        )
        frecords.append(dict(a=a.start, b=a.end, gt=ref, est=a.metres, valid=True))
    all_rows.extend([dict(method="foundation_archive", **r) for r in frecords])
    result["foundation_archive"] = {
        fold: metrics(frecords, fold) for fold in ("early", "late", "all")
    }
    all_providers["foundation_archive"] = anchors
    replay_rows = []
    for base, (xyz, valid) in paths.items():
        for provider in [
            "foundation_archive",
            "dense_fixed",
            "sparse_fixed",
            "dense_joint",
            "sparse_joint",
            "dense_autocal",
            "sparse_autocal",
            "dense_shrink",
            "sparse_shrink",
        ]:
            if provider not in all_providers or provider == base:
                continue
            # Skip by original window index, not index among accepted windows.
            lookup = {round(a.start, 6): a for a in all_providers[provider]}
            for stride in [1, 3, 5, 10]:
                used = [
                    lookup[round(a.start, 6)]
                    for a in anchors[::stride]
                    if round(a.start, 6) in lookup
                ]
                for lag in (0.0, 1.8):
                    corr, gain, audit = replay(ts, xyz, used, lag=lag)
                    est = interpolate(ts, corr, gtime)
                    late = gtime >= 60
                    replay_rows.append(
                        dict(
                            base=base,
                            provider=provider,
                            stride=stride,
                            lag=lag,
                            updates=len(audit),
                            APE_m=rigid_rmse(est, gxyz),
                            late_APE_m=rigid_rmse(est[late], gxyz[late])
                            if late.sum() > 3
                            else None,
                            gain_final=gain[-1],
                        )
                    )
    for base in ["dense_fixed", "dense_corrected", "dense_joint", "dense_autocal"]:
        if base not in paths:
            continue
        xyz, _ = paths[base]
        for provider in [
            "sparse_fixed",
            "sparse_joint",
            "sparse_autocal",
            "sparse_shrink",
        ]:
            if provider not in all_providers:
                continue
            for stride in [1, 3, 5, 10]:
                for lag in [0.0, 1.8]:
                    used = calibrate_stereo(
                        all_providers[provider], anchors, stride, lag
                    )
                    corr, gain, audit = replay(ts, xyz, used)
                    est = interpolate(ts, corr, gtime)
                    late = gtime >= 60
                    replay_rows.append(
                        dict(
                            base=base,
                            provider=provider + "+foundation_archive",
                            stride=stride,
                            lag=lag,
                            updates=len(audit),
                            APE_m=rigid_rmse(est, gxyz),
                            late_APE_m=rigid_rmse(est[late], gxyz[late])
                            if late.sum() > 3
                            else None,
                            gain_final=gain[-1],
                        )
                    )
    prefix = Path(out)
    Path(str(prefix) + "-metrics.json").write_text(json.dumps(result, indent=2))
    for suffix, rs in [("windows", all_rows), ("replay", replay_rows)]:
        with open(str(prefix) + "-" + suffix + ".csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ["npz", "ground", "anchors", "out"]:
        ap.add_argument(name)
    a = ap.parse_args()
    evaluate(a.npz, a.ground, a.anchors, a.out)
