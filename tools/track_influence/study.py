"""Saved-data CPU pilot, with measurement prediction and interventions separate."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp
from scipy.stats import rankdata, spearmanr

from tools.native_joint.motion_groups import fit_groups
from tools.native_joint.short_window import Pair, initial_pose, metric_points
from tools.native_joint.revisions import canonical_observations
from .core import epipolar_error, sensor_displacement, translation_fit


CASES = ("m3ed", "winter", "summer", "garden", "park", "rosario")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def association(gt, times, *, max_gap=.6):
    i = np.searchsorted(gt[:, 0], times, side="right")
    if np.any(i == 0) or np.any(i == len(gt)):
        raise ValueError("GT does not bracket exposure")
    if np.any(gt[i, 0]-gt[i-1, 0] > max_gap):
        raise ValueError("GT interpolation gap")
    return np.column_stack([np.interp(times, gt[:, 0], gt[:, k]) for k in (1, 2, 3)])


def auc(score, label):
    label = np.asarray(label, bool)
    n, m = label.sum(), (~label).sum()
    return None if not n or not m else float((rankdata(score)[label].sum()-n*(n+1)/2)/(n*m))


def correlation(a, b):
    a, b = np.asarray(a), np.asarray(b)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    return None if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0 else float(spearmanr(a, b).statistic)


def from_packet(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    m = json.loads(d.pop("metadata_json").item())
    j = len(d["timestamps_s"])-1
    ids, f = d["point_ids"], d["obs_frame"]
    # Longest eligible interval, selected without GT or residual ranking.
    for i in range(j):
        if d["timestamps_s"][j]-d["timestamps_s"][i] < .24:
            continue
        a, b = np.flatnonzero(f == i), np.flatnonzero(f == j)
        keys, ia, ib = np.intersect1d(ids[a], ids[b], return_indices=True)
        a, b = a[ia], b[ib]
        active = (d["rho_precision"][a] > 0) & (d["rho"][a] > 0)
        if active.sum() < 20:
            continue
        a, b, keys = a[active], b[active], keys[active]
        pair = Pair(d["uv"][a], d["uv"][b], d["rho"][a], d["rho_precision"][a],
                    np.empty((0, 3)), np.empty(0), 1.)
        return pair, d["intrinsics"], d["timestamps_s"][[i, j]], m, keys, d["confidence"][b]
    raise ValueError("No eligible interval with twenty depth anchors")


def reference(root, case):
    base = root/"snapshot-final/references"/case
    cal = yaml.safe_load((base/"intrinsics.yaml").read_text())
    gt = np.loadtxt(base/("reference/gt.txt" if case in ("winter", "summer") else "gt_tum.txt"))
    if case in ("winter", "summer"):
        lever = np.asarray(cal["lever_GT_in_imu"])
    elif (base/"lever.yaml").exists():
        item = yaml.safe_load((base/"lever.yaml").read_text())
        lever = np.asarray(item["prism"]["position_in_imu"])
    else:
        lever = np.zeros(3)
    T = np.asarray(cal["T_imu_rect"])
    r = T[:3, :3].T @ (lever-T[:3, 3])
    return cal, gt, r


def evaluate_pairs(root, out, *, random_trials=30):
    rows, skipped, detail = [], [], []
    for case in CASES:
        cal, gt, lever = reference(root, case)
        for path in sorted((root/"inputs"/case).glob("*.npz")):
            try:
                pair, K, times, metadata, keys, confidence = from_packet(path)
                if not np.allclose(metadata["T_body_camera"], cal["T_imu_rect"]):
                    raise ValueError("Extrinsic mismatch")
                seed, seed_ok = initial_pose(pair, K)
                if not seed_ok:
                    raise ValueError("No valid visual rotation proposal")
                membership, _, split = fit_groups(pair, K, cal["width"], cal["height"])
                if not split:
                    membership = np.ones(len(pair.rho))
                X = metric_points(pair, K) @ seed[:3, :3].T
                full, influence, _ = translation_fit(X, pair.target, K, seed[:3, 3])
                weighted, _, _ = translation_fit(X, pair.target, K, seed[:3, 3], membership)
                remove = max(1, len(X)//4)
                order = np.argsort(membership, kind="stable")
                keep = np.ones(len(X)); keep[order[:remove]] = 0
                selected, _, _ = translation_fit(X, pair.target, K, seed[:3, 3], keep)
                rng = np.random.default_rng(20261215+int(path.stem[1:]))
                random_motion = []
                for _ in range(random_trials):
                    keep_random = np.ones(len(X))
                    keep_random[rng.choice(len(X), remove, replace=False)] = 0
                    value, _, _ = translation_fit(X, pair.target, K, seed[:3, 3], keep_random)
                    random_motion.append(sensor_displacement(seed[:3, :3], value, lever))
                # All fitting, weights and choices above are complete before GT is read.
                positions = association(gt, times)
                truth = float(np.linalg.norm(positions[1]-positions[0]))
                motion = {name: sensor_displacement(seed[:3, :3], value, lever)
                          for name, value in (("all", full), ("weighted", weighted), ("remove25", selected))}
                errors = {name: abs(value-truth) for name, value in motion.items()}
                random_errors = np.abs(np.asarray(random_motion)-truth)
                row = dict(case=case, packet=path.name, first_s=float(times[0]), last_s=float(times[1]),
                           tracks=len(X), split=bool(split), GT_motion_m=truth,
                           **{name+"_motion_m": value for name, value in motion.items()},
                           **{name+"_error_m": value for name, value in errors.items()},
                           random25_median_error_m=float(np.median(random_errors)),
                           random25_p10_error_m=float(np.quantile(random_errors, .1)),
                           random25_p90_error_m=float(np.quantile(random_errors, .9)),
                           min_membership=float(membership.min()),
                           median_confidence=float(np.nanmedian(confidence)),
                           source_sha256=sha(path))
                rows.append(row)
                # An exact deletion test on a fixed, predeclared middle packet per case.
                paths = sorted((root/"inputs"/case).glob("*.npz"))
                if path == paths[len(paths)//2]:
                    for n in range(len(X)):
                        keep_one = np.ones(len(X)); keep_one[n] = 0
                        value, _, _ = translation_fit(X, pair.target, K, full, keep_one)
                        error = abs(sensor_displacement(seed[:3, :3], value, lever)-truth)
                        detail.append(dict(case=case, packet=path.name, point_id=int(keys[n]),
                                           low_confidence=float(1-confidence[n]),
                                           model_badness=float(1-membership[n]),
                                           predicted_pose_sensitivity_m=float(np.linalg.norm(influence[n])),
                                           actual_pose_change_m=float(np.linalg.norm(value-full)),
                                           error_reduction_when_removed_m=float(errors["all"]-error)))
            except (ValueError, np.linalg.LinAlgError, cv2.error, KeyError) as exc:
                skipped.append(dict(case=case, packet=path.name, reason=str(exc)))
        print(case, "completed", sum(r["case"] == case for r in rows), flush=True)
    write_csv(out/"pairs.csv", rows)
    write_csv(out/"individual-deletions.csv", detail)
    summary = {}
    for case in CASES:
        group = [r for r in rows if r["case"] == case]
        if not group:
            continue
        summary[case] = dict(packets=len(group), split_packets=sum(r["split"] for r in group),
                             intervals_seconds=[min(r["first_s"] for r in group), max(r["last_s"] for r in group)])
        for name in ("all", "weighted", "remove25", "random25_median"):
            values = np.asarray([r[name+"_error_m"] for r in group])
            summary[case][name+"_mean_abs_step_length_error_m"] = float(values.mean())
            summary[case][name+"_median_abs_step_length_error_m"] = float(np.median(values))
        active = [r for r in group if r["split"]]
        summary[case]["split_weighted_better_than_all"] = sum(r["weighted_error_m"] < r["all_error_m"] for r in active)
        sample = [r for r in detail if r["case"] == case]
        if sample:
            summary[case]["individual_deletion_tracks"] = len(sample)
            summary[case]["sensitivity_spearman"] = correlation(
                [r["predicted_pose_sensitivity_m"] for r in sample],
                [r["actual_pose_change_m"] for r in sample])
            summary[case]["badness_vs_actual_error_reduction_spearman"] = correlation(
                [r["model_badness"] for r in sample],
                [r["error_reduction_when_removed_m"] for r in sample])
    return dict(cases=summary, skipped=skipped, random_trials=random_trials,
                scope="Offline local translation diagnostic; visual rotation frozen; GT sensor step-length error, not APE or pure tracker GT")


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def evaluate_revisions(root, cache, out):
    # Source times come only from recorded packet exports, never guessed frame FPS.
    times = {}
    for path in sorted((root/"inputs/m3ed").glob("*.npz")):
        with np.load(path) as z:
            first = json.loads(z["metadata_json"].item())["seed_span_first"]
            for i, t in enumerate(z["timestamps_s"], first):
                if i in times and abs(times[i]-t) > 1.e-9:
                    raise ValueError("Inconsistent exposure clock")
                times[i] = float(t)
    cal, gt, _ = reference(root, "m3ed")
    K = np.array([[cal["fx"], 0, cal["cx"]], [0, cal["fy"], cal["cy"]], [0, 0, 1.]])
    Tbc = np.asarray(cal["T_imu_rect"])
    gt_rot = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:8]))
    pose = {}
    for i, t in times.items():
        if gt[0, 0] <= t < gt[-1, 0]:
            body = np.eye(4); body[:3, :3] = gt_rot(t).as_matrix()
            body[:3, 3] = association(gt, [t], max_gap=.3)[0]
            pose[i] = body @ Tbc
    data = {k: [] for k in ("source", "target", "point", "xy", "prediction", "confidence", "query", "visible")}
    hashes = []
    for path in sorted(cache.glob("frame_*.npz")):
        fid = int(path.stem.split("_")[-1])
        with np.load(path) as z:
            q, tr, vis = z["queries"][0], z["tracks"][0], z["visibility"][0]
            confidence = z["confidence"][0] if "confidence" in z else np.full(vis.shape, np.nan)
        start = fid-len(tr)
        if start < 0 or fid-1 > max(times):
            continue
        hashes.append(dict(path=str(path), sha256=sha(path)))
        source = start+q[:, 0].astype(int)
        pid = source*100+np.arange(len(q)) % 100
        for j in range(len(tr)):
            frame = start+j
            if frame not in pose:
                continue
            valid = np.array([s in pose for s in source]) & (source < frame)
            n = int(valid.sum())
            if not n:
                continue
            data["source"].append(source[valid]); data["target"].append(np.full(n, frame, int))
            data["point"].append(pid[valid]); data["xy"].append(tr[j, valid].astype(float))
            data["prediction"].append(np.full(n, fid-1, int))
            data["confidence"].append(confidence[j, valid]); data["query"].append(q[valid, 1:].astype(float))
            data["visible"].append(vis[j, valid] > .5)
    d = {k: np.concatenate(v) for k, v in data.items()}
    canonical = canonical_observations(d["source"], d["target"], d["point"], d["xy"],
                                       np.repeat(d["visible"][:, None], 2, axis=1), d["prediction"],
                                       available_prediction=int(d["prediction"].max()))
    a = canonical.indices
    rows = []
    for source, target in sorted(set(zip(d["source"][a], d["target"][a]))):
        idx = np.flatnonzero((d["source"][a] == source) & (d["target"][a] == target))
        rel = np.linalg.inv(pose[target]) @ pose[source]
        t = rel[:3, 3]
        if np.linalg.norm(t) < .02:
            continue
        tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        invK = np.linalg.inv(K)
        F = invK.T @ tx @ rel[:3, :3] @ invK
        p = a[idx]
        error = epipolar_error(d["query"][p], d["xy"][p], F)
        for k, ix in enumerate(idx):
            if (not d["visible"][p[k]] or canonical.valid_revision_count[ix] < 2
                    or not np.isfinite(error[k])):
                continue
            C = canonical.covariance_px2[ix]
            rows.append(dict(point_id=int(d["point"][p[k]]), source=int(source), target=int(target),
                source_s=times[source], target_s=times[target],
                             prediction=int(d["prediction"][p[k]]),
                             revisions=int(canonical.valid_revision_count[ix]),
                             track_age_frames=int(target-source),
                             uncertainty_px=float(np.sqrt(np.trace(C))),
                             low_confidence=float(1-d["confidence"][p[k]]),
                             GT_epipolar_error_px=float(error[k])))
    write_csv(out/"m3ed-revision-error.csv", rows)
    (out/"cache-provenance.json").write_text(json.dumps(hashes, indent=2))
    err = np.array([r["GT_epipolar_error_px"] for r in rows])
    score = np.array([r["uncertainty_px"] for r in rows])
    conf = np.array([r["low_confidence"] for r in rows])
    # Tracks/revisions are dependent. Bootstrap time blocks, never individual rows.
    block = np.floor(np.array([r["source_s"] for r in rows])/2.).astype(int)
    blocks = [np.flatnonzero(block == k) for k in np.unique(block)]
    rng = np.random.default_rng(20261215)
    boots = []
    for _ in range(300):
        idx = np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))])
        boots.append((auc(score[idx], err[idx] > 3), correlation(score[idx], err[idx])))
    strata = []
    age = np.array([r["track_age_frames"] for r in rows])
    count = np.array([r["revisions"] for r in rows])
    for a, n in sorted(set(zip(age, count))):
        active = (age == a) & (count == n)
        if active.sum() >= 50:
            strata.append(dict(age_frames=int(a), revisions=int(n), observations=int(active.sum()),
                               spearman=correlation(score[active], err[active])))
    quintiles = []
    for ids in np.array_split(np.argsort(score, kind="stable"), 5):
        quintiles.append(dict(n=len(ids), median_uncertainty_px=float(np.median(score[ids])),
                              median_epipolar_error_px=float(np.median(err[ids])),
                              fraction_above_3px=float(np.mean(err[ids] > 3))))
    return dict(rows=len(rows), source_cache_packets=len(hashes),
                unique_points=len(set(r["point_id"] for r in rows)),
                revision_spearman=correlation(score, err), confidence_spearman=correlation(conf, err),
                revision_auc_3px=auc(score, err > 3),
                auc_threshold_sensitivity={str(k): auc(score, err > k) for k in (1, 2, 3, 5)},
                bootstrap_blocks=len(blocks), bootstrap_block_seconds=2.,
                bootstrap_auc_95pct=np.quantile([b[0] for b in boots], [.025, .975]).tolist(),
                bootstrap_spearman_95pct=np.quantile([b[1] for b in boots], [.025, .975]).tolist(),
                controlled_age_revision_strata=strata,
                confidence_available_rows=int(np.isfinite(conf).sum()),
                confidence_auc_3px=auc(conf[np.isfinite(conf)], err[np.isfinite(conf)] > 3),
                error_median_px=float(np.median(err)), quintiles=quintiles,
                scope="GT epipolar inconsistency, not full 2D tracking error. Cached offline CT3; no depth and no GT in uncertainty score.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--saved", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    start = time.perf_counter()
    result = dict(draft=True, GPU_jobs=0,
                  pair_test=evaluate_pairs(args.saved, args.out),
                  revision_test=evaluate_revisions(args.saved, args.cache, args.out))
    result["CPU_wall_seconds"] = time.perf_counter()-start
    (args.out/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
