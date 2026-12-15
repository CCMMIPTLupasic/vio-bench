"""Preselected FoMo stress examples from the earlier shadow diagnostic.

These are deliberately selected failure cases, reported separately from the
six-case fixed-window pilot. Manual polygons and GT are used only for scoring.
"""

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from tools.native_joint.motion_groups import fit_groups
from tools.native_joint.short_window import Pair, initial_pose, metric_points
from .core import sensor_displacement, translation_fit
from .study import association, auc, correlation, sha, write_csv


POLYGONS = {
    769: [[150,405],[226,301],[268,260],[289,236],[340,235],[353,209],[381,211],
          [392,202],[406,213],[444,209],[466,229],[494,229],[642,342],[642,405]],
    805: [[154,405],[221,298],[268,263],[301,232],[339,232],[346,209],[361,209],
          [368,200],[381,211],[413,212],[434,229],[469,231],[641,346],[641,405]],
}


def run(root, out):
    out.mkdir(exist_ok=False)
    module = root/"package-cross/runtime/registered_depth.py"
    spec = importlib.util.spec_from_file_location("stress_registered_depth", module)
    registered = importlib.util.module_from_spec(spec); spec.loader.exec_module(registered)
    records, individual = [], []
    for case in ("winter", "summer"):
        folder = root/"diagnostic"/case
        cal = yaml.safe_load((folder/"metadata/intrinsics.yaml").read_text())
        K = np.array([[cal["fx"], 0, cal["cx"]], [0, cal["fy"], cal["cy"]], [0, 0, 1.]])
        T = np.asarray(cal["T_imu_rect"])
        lever = T[:3, :3].T @ (np.asarray(cal["lever_GT_in_imu"])-T[:3, 3])
        with (folder/"metadata/data.csv").open() as f:
            times = np.array([int(r[0])*1.e-9 for r in csv.reader(f) if r and r[0].strip().isdigit()])
        gt = np.loadtxt(root/"package-cross/reference"/(case+"-GT.txt"))
        for path in sorted((folder/"track_cache").glob("*.npz")):
            fid = int(path.stem.split("_")[-1]); i, j = fid-2, fid-1
            with np.load(path) as z:
                uv, target = z["tracks"][0, -2:].astype(float)
                visible = (z["visibility"][0, -2:] > .5).all(0)
                confidence = z["confidence"][0, -1].astype(float)
            depth_path = folder/"depth"/(str(i)+".npz")
            with np.load(depth_path) as z:
                depth = z["depth_m"]
            rho_map, p_map = registered.inverse_depth_prior(
                depth, z_min=.3, z_max=40, sigma_abs_m=.03, sigma_rel=.02,
                edge_relative=.1, max_precision=1.e6, noise_model="disparity",
                sigma_disp_px=.5, stereo_fb=cal["fx"]*cal["baseline_m"])
            valid = visible.copy()
            for xy in (uv, target):
                valid &= np.isfinite(xy).all(1) & (xy >= 20).all(1) & (xy < [620, 380]).all(1)
            ids = np.flatnonzero(valid)
            x, y = np.rint(uv[ids]).astype(int).T
            ids = ids[(rho_map[y, x] > 0) & (p_map[y, x] > 0)]
            x, y = np.rint(uv[ids]).astype(int).T
            pair = Pair(uv[ids], target[ids], rho_map[y, x], p_map[y, x],
                        np.empty((0, 3)), np.empty(0), 1.)
            seed, ok = initial_pose(pair, K)
            if not ok:
                raise ValueError("Stress case has no visual proposal")
            weights, _, split = fit_groups(pair, K, 640, 400)
            if not split:
                weights = np.ones(len(ids))
            X = metric_points(pair, K) @ seed[:3, :3].T
            full, influence, _ = translation_fit(X, pair.target, K, seed[:3, 3])
            weighted, _, _ = translation_fit(X, pair.target, K, seed[:3, 3], weights)
            keep = np.ones(len(ids)); keep[np.argsort(weights, kind="stable")[:len(ids)//4]] = 0
            dropped, _, _ = translation_fit(X, pair.target, K, seed[:3, 3], keep)
            rng = np.random.default_rng(fid)
            random_motion = []
            for _ in range(100):
                keep = np.ones(len(ids)); keep[rng.choice(len(ids), len(ids)//4, replace=False)] = 0
                fit, _, _ = translation_fit(X, pair.target, K, seed[:3, 3], keep)
                random_motion.append(sensor_displacement(seed[:3, :3], fit, lever))
            # Scoring only below this line.
            positions = association(gt, times[[i, j]])
            truth = float(np.linalg.norm(positions[1]-positions[0]))
            motion = {key: sensor_displacement(seed[:3, :3], fit, lever)
                      for key, fit in (("all", full), ("weighted", weighted), ("drop25", dropped))}
            errors = {key: abs(value-truth) for key, value in motion.items()}
            row = dict(case=case, packet=fid, tracks=len(ids), split=bool(split),
                       GT_motion_m=truth, motion_m=motion, absolute_step_length_error_m=errors,
                       random25_median_error_m=float(np.median(np.abs(np.asarray(random_motion)-truth))),
                       source_sha256=sha(path), depth_sha256=sha(depth_path))
            if case == "winter" and fid in POLYGONS:
                polygon = np.asarray(POLYGONS[fid], np.int32)
                distance = np.array([cv2.pointPolygonTest(polygon, tuple(p), True) for p in pair.target])
                score = np.abs(distance) > 12
                label = distance > 12
                row["manual_shadow_score"] = dict(
                    labels_used_in_fit=False, observations=int(score.sum()),
                    geometry_auc=auc((1-weights)[score], label[score]),
                    tracker_confidence_auc=auc((1-confidence[ids])[score], label[score]),
                    inside_median_weight=float(np.median(weights[distance > 12])),
                    outside_median_weight=float(np.median(weights[distance < -12])),
                    inside_median_tracker_confidence=float(np.median(confidence[ids][distance > 12])),
                    outside_median_tracker_confidence=float(np.median(confidence[ids][distance < -12])))
                for n in range(len(ids)):
                    keep = np.ones(len(ids)); keep[n] = 0
                    fit, _, _ = translation_fit(X, pair.target, K, full, keep)
                    error = abs(sensor_displacement(seed[:3, :3], fit, lever)-truth)
                    individual.append(dict(case=case, packet=fid, point_slot=int(ids[n]),
                        model_badness=float(1-weights[n]),
                        pose_sensitivity_m=float(np.linalg.norm(influence[n])),
                        actual_pose_change_m=float(np.linalg.norm(fit-full)),
                        error_reduction_when_removed_m=float(errors["all"]-error)))
                sample = [r for r in individual if r["packet"] == fid]
                row["individual_badness_vs_error_reduction_spearman"] = correlation(
                    [r["model_badness"] for r in sample],
                    [r["error_reduction_when_removed_m"] for r in sample])
            records.append(row)
    write_csv(out/"individual-deletions.csv", individual)
    result = dict(draft=True, GT_used_in_fit=False, GPU_jobs=0,
                  depth_decoder_sha256=sha(module), rows=records,
                  scope="Preselected stress cases, local translation with fixed visual rotation, not full trajectory APE")
    (out/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--saved", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); cv2.setNumThreads(1); run(a.saved, a.out)
