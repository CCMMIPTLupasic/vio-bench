#!/usr/bin/env python3
"""M3ED (https://m3ed.io, public S3 bucket m3ed-dist) -> vio-bench layout (ASL + TUM GT + per-sequence configs).

Reads <seq>_data.h5 (only the OVC group: grayscale stereo 1280x800 @ 25 Hz, VN-100T IMU @ 400 Hz, Kalibr calib;
events / lidar are not touched) and <seq>_pose_gt.h5 (FasterLIO/map GT of the Prophesee-left camera, ~10 Hz).

Frames / conventions (M3ED): every calib has T_to_prophesee_left = T_P_x (p_P = T p_x); pose_gt Cn_T_C0 maps points of
the first GT camera frame C0 into camera frame Cn (C = Prophesee left), so the GT camera pose is T_W_Cn = inv(Cn_T_C0)
with W = C0 (not gravity aligned -> SE(3)/Sim(3) alignment). Timestamps (ovc/ts, ovc/imu/ts, pose ts) are microseconds
on one clock.

Output (<out>):
  asl/mav0/cam0/{data/<ns>.png, data.csv}   OVC left (distorted, as recorded)
  asl/mav0/cam1/{data/<ns>.png, data.csv}   OVC right (--right)
  asl/mav0/imu0/data.csv                    t[ns], w xyz [rad/s], a xyz [m/s^2]  (IMU frame)
  gt_tum.txt                                GT pose of the IMU/body frame: T_W_B = T_W_C T_P_imu, seconds  (CONTRACT)
  gt_cam_tum.txt                            GT pose of the Prophesee-left camera (as provided)
  calib.yaml                                all OVC calibration + derived T_imu_cam0/T_imu_cam1
  dbafusion.yaml                            DBA-Fusion config for this sequence (methods/dbafusion/configs format)

usage: python tools/m3ed/m3ed_to_asl.py --data-h5 X_data.h5 --pose-h5 X_pose_gt.h5 --out data/m3ed/X [--right]
"""
import argparse
import concurrent.futures as cf
import json
import os

import cv2
import h5py
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot

# VectorNav VN-100 Allan parameters from the ROVER calibration (calib_vn100.yaml, same sensor family as the VN-100T);
# DBA-Fusion gets them x2 like the ROVER T265 config (UNTUNED)
VN100 = dict(accel_noise_density=0.011471848130681066, gyro_noise_density=0.0005401500066530939,
             accel_random_walk=0.001591704, gyro_random_walk=1.0473874193084335e-05)


def calib(g):
    c = g["calib"]
    return dict(model=c["camera_model"][()].decode(), distortion_model=c["distortion_model"][()].decode(),
                intrinsics=c["intrinsics"][()].tolist(), distortion=c["distortion_coeffs"][()].tolist(),
                resolution=c["resolution"][()].tolist(), T_P_cam=c["T_to_prophesee_left"][()].tolist())


def write_cam(dset, ts_us, out_dir, workers=8):
    os.makedirs(f"{out_dir}/data", exist_ok=True)
    ns = (ts_us.astype(np.int64) * 1000)
    # h5py reads are not thread safe -> read in the main thread in blocks, encode PNGs in a pool
    with cf.ThreadPoolExecutor(workers) as ex:
        for a in range(0, len(ns), 64):
            block = dset[a:a + 64]
            list(ex.map(lambda k: cv2.imwrite(f"{out_dir}/data/{ns[a + k]}.png", block[k][..., 0]), range(len(block))))
    with open(f"{out_dir}/data.csv", "w") as f:
        f.write("#timestamp [ns],filename\n")
        f.writelines(f"{t},{t}.png\n" for t in ns)
    return len(ns)


def plain(o):
    """numpy scalars/arrays -> plain python (yaml.safe_dump cannot represent numpy types)"""
    return json.loads(json.dumps(o, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x)))


def tum(path, t_s, T):
    q = Rot.from_matrix(T[:, :3, :3]).as_quat()
    with open(path, "w") as f:
        for t, p, qq in zip(t_s, T[:, :3, 3], q):
            f.write(f"{t:.6f} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {qq[0]:.9f} {qq[1]:.9f} {qq[2]:.9f} {qq[3]:.9f}\n")


def dbaf_config(seq, left, T_imu_cam0, cam_rate, imu_rate):
    fx, fy, cx, cy = left["intrinsics"]
    w, h = left["resolution"]
    ds = VN100
    return {
        "dataset": f"m3ed_{seq}",
        "camera": {"model": left["distortion_model"], "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                   "distortion": left["distortion"], "width": int(w), "height": int(h)},
        "T_imu_cam": [float(x) for x in np.asarray(T_imu_cam0).ravel()],
        "imu": {"rate_hz": int(round(imu_rate)), "gyro_unit": "rad_s", "datasheet": ds,
                "dbaf_noise": [2 * ds["accel_noise_density"], 2 * ds["gyro_noise_density"],
                               2 * ds["accel_random_walk"], 2 * ds["gyro_random_walk"]],
                "init_pose_sigma": [0.1, 0.1, 0.0001, 0.0001, 0.0001, 0.0001],
                "init_bias_sigma": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]},
        "stride": max(1, int(round(cam_rate / 8.0))),   # ~8 Hz keyframe candidates (ROVER: 30 Hz / 4)
        "clahe": True,
        "dbaf": {"buffer": 80, "max_factors": 48, "beta": 0.3, "filter_thresh": 2.4, "warmup": 8, "keyframe_thresh": 3.0,
                 "frontend_thresh": 16.0, "frontend_window": 5, "frontend_radius": 2, "frontend_nms": 1,
                 "active_window": 12, "inac_range": 3, "backend_thresh": 22.0, "backend_radius": 2, "backend_nms": 3,
                 "upsample": False, "visual_only": 0, "far_threshold": 0.02, "translation_threshold": 0.1,
                 "mask_threshold": -1.0, "skip_edge": [-4, -5, -6]},   # = configs/rover_t265.yaml
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-h5", required=True)
    ap.add_argument("--pose-h5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--right", action="store_true", help="also export the right OVC camera (cam1)")
    a = ap.parse_args()
    seq = os.path.basename(a.out.rstrip("/"))
    mav = f"{a.out}/asl/mav0"
    os.makedirs(f"{mav}/imu0", exist_ok=True)
    with h5py.File(a.data_h5, "r") as h, h5py.File(a.pose_h5, "r") as hp:
        ovc = h["ovc"]
        left, right = calib(ovc["left"]), calib(ovc["right"])
        T_P_imu = np.array(ovc["imu/calib/T_to_prophesee_left"])
        T_imu_cam0 = np.linalg.inv(T_P_imu) @ np.array(left["T_P_cam"])
        T_imu_cam1 = np.linalg.inv(T_P_imu) @ np.array(right["T_P_cam"])
        ts = np.array(ovc["ts"])
        n0 = write_cam(ovc["left/data"], ts, f"{mav}/cam0")
        n1 = write_cam(ovc["right/data"], ts, f"{mav}/cam1") if a.right else 0
        its = np.array(ovc["imu/ts"]); acc = np.array(ovc["imu/accel"]); gyr = np.array(ovc["imu/omega"])
        # some M3ED IMU rows are invalid (NaN values, stamps outside the camera span): drop them
        ok = (its >= ts[0] - 1_000_000) & (its <= ts[-1] + 1_000_000) & np.isfinite(acc).all(1) & np.isfinite(gyr).all(1)
        its, acc, gyr = its[ok], acc[ok], gyr[ok]
        o = np.argsort(its, kind="stable"); its, acc, gyr = its[o], acc[o], gyr[o]
        keep = np.concatenate([[True], np.diff(its) > 0])
        with open(f"{mav}/imu0/data.csv", "w") as f:
            f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
                    "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
            for t, w, ac in zip(its[keep], gyr[keep], acc[keep]):
                f.write(f"{t * 1000},{w[0]:.9f},{w[1]:.9f},{w[2]:.9f},{ac[0]:.9f},{ac[1]:.9f},{ac[2]:.9f}\n")
        Cn_T_C0 = np.array(hp["Cn_T_C0"]); pts = np.array(hp["ts"])
        T_W_C = np.linalg.inv(Cn_T_C0)
        tum(f"{a.out}/gt_cam_tum.txt", pts * 1e-6, T_W_C)
        tum(f"{a.out}/gt_tum.txt", pts * 1e-6, T_W_C @ T_P_imu)
        cam_rate = float((len(ts) - 1) / ((ts[-1] - ts[0]) * 1e-6))
        imu_rate = float((keep.sum() - 1) / ((its[-1] - its[0]) * 1e-6))
        meta = {"seq": seq, "n_imu_dropped_invalid_ts": int((~ok).sum()), "n_cam0": n0, "n_cam1": n1, "n_imu": int(keep.sum()), "n_gt": int(len(pts)),
                "cam_rate_hz": cam_rate, "imu_rate_hz": imu_rate, "duration_s": float((ts[-1] - ts[0]) * 1e-6),
                "gt_rate_hz": float((len(pts) - 1) / ((pts[-1] - pts[0]) * 1e-6)),
                "gt_path_length_m": float(np.linalg.norm(np.diff(T_W_C[:, :3, 3], axis=0), axis=1).sum())}
    cal = {"cam0": left, "cam1": right, "T_P_imu": T_P_imu.tolist(), "T_imu_cam0": T_imu_cam0.tolist(),
           "T_imu_cam1": T_imu_cam1.tolist(), "imu": {"model": "VectorNav VN-100T", "rate_hz": imu_rate, **VN100},
           "note": "T_P_x maps points of sensor x into the Prophesee-left camera frame (M3ED calib/T_to_prophesee_left)"}
    yaml.safe_dump(plain(cal), open(f"{a.out}/calib.yaml", "w"), sort_keys=False)
    yaml.safe_dump(plain(dbaf_config(seq, left, T_imu_cam0, cam_rate, imu_rate)), open(f"{a.out}/dbafusion.yaml", "w"),
                   sort_keys=False)
    json.dump(plain(meta), open(f"{a.out}/manifest.json", "w"), indent=1)
    print(json.dumps(plain(meta)))


if __name__ == "__main__":
    main()
