#!/usr/bin/env python3
"""Rosario dataset v1 (soybean field, IJRR 2019; http://fs01.cifasis-conicet.gov.ar:90/robot/) -> vio-bench layout.

Input: sequenceXX.bag (ZED stereo 672x376 15 Hz rolling shutter on /stereo/{left,right}/image_raw, LSM6DS0 IMU on /imu,
GPS-RTK, odometry), calibrationXX.yaml (Kalibr: cam0/cam1 pinhole-radtan, T_cam_imu), sequenceXX_gt.txt (TUM, RTK
position of the GPS antenna, UTM axes, origin = first fix, identity quaternions).

Output (<out>), same files as tools/m3ed/m3ed_to_asl.py so stereo_rect.py and the M3ED kernels' code apply:
  asl/mav0/{cam0,cam1}/data/<left ns>.png (gray), data.csv   pairs matched within 5 ms, named by the left stamp
  asl/mav0/imu0/data.csv     t[ns], w [rad/s], a [m/s^2]  (units auto-detected and converted, see `imu_units`)
  calib.yaml                 cam0/cam1 {intrinsics, distortion, distortion_model, resolution}, T_imu_cam0/1, imu{...}
  gt_tum.txt                 the RTK GT as given (GPS antenna position)
  lever.yaml                 prism.position_in_imu = GPS antenna in the IMU frame (for evaluate.py/speed_eval.py
                             --lever-arm-calib): from the calib's gps/imu base_link poses
  dbafusion.yaml             methods/dbafusion/configs/rover_t265.yaml with this camera / T_imu_cam / IMU rate
  manifest.json

IMU noise: Rosario publishes none in the calib; the LSM6DS0 is a consumer MEMS like the T265 BMI055, so the ROVER
T265 Kalibr values are used (DBA-Fusion and ORB-SLAM3 get them x2, as on ROVER). UNTUNED.

usage: python tools/rosario/rosario_to_asl.py --bag sequence03.bag --calib calibration03.yaml --gt sequence03_gt.txt --out <dir>
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
T265_IMU = dict(accel_noise_density=0.017406273886926244, gyro_noise_density=0.003235643391462107,
                accel_random_walk=0.012393508837042726, gyro_random_walk=7.056778665898092e-05)


def imu_units(acc, gyr):
    """Scale factors to m/s^2 and rad/s from the data: |a| at rest ~ 9.81 (m/s^2), ~1 (g) or ~1000 (mg);
    gyro in deg/s if its 99th percentile exceeds 3 (rad/s would mean > 170 deg/s on a slow field robot)."""
    na = float(np.median(np.linalg.norm(acc, axis=1)))
    sa = 1.0 if 7 < na < 13 else 9.80665 if 0.7 < na < 1.3 else 9.80665e-3 if 700 < na < 1300 else None
    assert sa, f"accelerometer units unknown (median |a| = {na})"
    sg = np.pi / 180 if np.percentile(np.abs(gyr), 99) > 3 else 1.0
    return sa, sg, na


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True); ap.add_argument("--calib", required=True); ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--left", default="/stereo/left/image_raw"); ap.add_argument("--right", default="/stereo/right/image_raw")
    ap.add_argument("--imu", default="/imu")
    a = ap.parse_args()
    from _common import TYPESTORE, decode_image
    from rosbags.rosbag1 import Reader

    mav = f"{a.out}/asl/mav0"
    for d in ("cam0/data", "cam1/data", "imu0"):
        os.makedirs(f"{mav}/{d}", exist_ok=True)
    left, right, imu = [], {}, []
    rdir = f"{a.out}/_right"
    os.makedirs(rdir, exist_ok=True)
    with Reader(a.bag) as r:
        print("topics:", sorted((c.topic, c.msgtype) for c in r.connections), flush=True)
        conns = [c for c in r.connections if c.topic in (a.left, a.right, a.imu)]
        for c, _, raw in r.messages(connections=conns):
            m = TYPESTORE.deserialize_ros1(raw, c.msgtype)
            ns = int(m.header.stamp.sec) * 1_000_000_000 + int(m.header.stamp.nanosec)
            if c.topic == a.imu:
                w, l = m.angular_velocity, m.linear_acceleration
                imu.append((ns, w.x, w.y, w.z, l.x, l.y, l.z))
                continue
            img = decode_image(m, c.msgtype)
            if img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if c.topic == a.left:
                cv2.imwrite(f"{mav}/cam0/data/{ns}.png", img)
                left.append(ns)
            else:
                cv2.imwrite(f"{rdir}/{ns}.png", img)
                right[ns] = True
    rk = np.array(sorted(right), dtype=np.int64)
    pairs = []
    for ns in sorted(left):
        j = int(np.searchsorted(rk, ns))
        c = min((k for k in (j - 1, j) if 0 <= k < len(rk)), key=lambda k: abs(int(rk[k]) - ns), default=None)
        if c is not None and abs(int(rk[c]) - ns) < 5_000_000:
            os.replace(f"{rdir}/{int(rk[c])}.png", f"{mav}/cam1/data/{ns}.png")
            pairs.append(ns)
        else:
            os.remove(f"{mav}/cam0/data/{ns}.png")
    for f in os.listdir(rdir):
        os.remove(f"{rdir}/{f}")
    os.rmdir(rdir)
    I = np.array(sorted(imu), dtype=np.float64)
    I = I[np.r_[True, np.diff(I[:, 0]) > 0]]
    # ORB-SLAM3's EuRoC loader needs IMU before the first image; DBA-Fusion indexes IMU past every image
    inside = [ns for ns in pairs if I[0, 0] + 5e7 < ns < I[-1, 0] - 5e7]
    for ns in set(pairs) - set(inside):
        for k in ("cam0", "cam1"):
            os.remove(f"{mav}/{k}/data/{ns}.png")
    pairs = inside
    for k in ("cam0", "cam1"):
        open(f"{mav}/{k}/data.csv", "w").write("#timestamp [ns],filename\n" + "".join(f"{ns},{ns}.png\n" for ns in pairs))
    sa, sg, na = imu_units(I[:, 4:7], I[:, 1:4])
    with open(f"{mav}/imu0/data.csv", "w") as f:
        f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
        for row in I:
            w, ac = row[1:4] * sg, row[4:7] * sa
            f.write(f"{int(row[0])},{w[0]:.9f},{w[1]:.9f},{w[2]:.9f},{ac[0]:.9f},{ac[1]:.9f},{ac[2]:.9f}\n")
    imu_rate = float((len(I) - 1) / ((I[-1, 0] - I[0, 0]) * 1e-9))
    cam_rate = float((len(pairs) - 1) / ((pairs[-1] - pairs[0]) * 1e-9))

    k = yaml.safe_load(open(a.calib))
    inv = np.linalg.inv
    T_imu_cam0, T_imu_cam1 = inv(np.array(k["cam0"]["T_cam_imu"])), inv(np.array(k["cam1"]["T_cam_imu"]))
    cam = lambda c: dict(model=c["camera_model"], distortion_model=c["distortion_model"], intrinsics=c["intrinsics"],
                         distortion=c["distortion_coeffs"], resolution=c["resolution"])
    cal = dict(cam0=cam(k["cam0"]), cam1=cam(k["cam1"]), T_imu_cam0=T_imu_cam0.tolist(), T_imu_cam1=T_imu_cam1.tolist(),
               imu=dict(model="LSM6DS0 (noise: ROVER T265 BMI055 values, untuned)", rate_hz=imu_rate, **T265_IMU),
               note="Rosario v1 calibration (Kalibr), converted by tools/rosario/rosario_to_asl.py")
    yaml.safe_dump(cal, open(f"{a.out}/calib.yaml", "w"), sort_keys=False)
    # GPS antenna in the IMU frame: both poses are given in base_link; rotation_imu_baselink maps IMU axes to base_link
    # (checked: it sends IMU +z, the camera's forward, to base_link +x, the robot's forward)
    R_bi = Rotation.from_quat(k["imu"]["rotation_imu_baselink"])
    arm = R_bi.inv().apply(np.array(k["gps"]["position_gps_baselink"]) - np.array(k["imu"]["position_imu_baselink"]))
    yaml.safe_dump(dict(prism=dict(position_in_imu=[float(x) for x in arm],
                                   note="GPS antenna (GT point) in the IMU frame, from calibrationXX.yaml gps/imu base_link poses")),
                   open(f"{a.out}/lever.yaml", "w"))
    gt = np.loadtxt(a.gt, ndmin=2)
    np.savetxt(f"{a.out}/gt_tum.txt", gt, fmt="%.9f")
    cfg = yaml.safe_load(open(os.path.join(HERE, "..", "..", "methods", "dbafusion", "configs", "rover_t265.yaml")))
    fx, fy, cx, cy = k["cam0"]["intrinsics"]
    w, h = k["cam0"]["resolution"]
    cfg.update(dataset="rosario", T_imu_cam=[float(x) for x in T_imu_cam0.ravel()], stride=max(1, round(cam_rate / 7.5)),
               camera=dict(model="radtan", fx=fx, fy=fy, cx=cx, cy=cy, distortion=k["cam0"]["distortion_coeffs"], width=w, height=h))
    cfg["imu"].update(rate_hz=int(round(imu_rate)), datasheet=T265_IMU,
                      dbaf_noise=[2 * T265_IMU[x] for x in ("accel_noise_density", "gyro_noise_density", "accel_random_walk", "gyro_random_walk")])
    yaml.safe_dump(cfg, open(f"{a.out}/dbafusion.yaml", "w"), sort_keys=False)
    man = dict(n_left=len(left), n_right=len(right), n_pairs=len(pairs), n_imu=len(I), cam_rate_hz=cam_rate, imu_rate_hz=imu_rate,
               imu_acc_scale=sa, imu_gyro_scale=sg, imu_acc_norm_raw_median=na, lever_arm_m=float(np.linalg.norm(arm)),
               cam_span_s=[pairs[0] * 1e-9, pairs[-1] * 1e-9], imu_span_s=[I[0, 0] * 1e-9, I[-1, 0] * 1e-9],
               gt_span_s=[float(gt[0, 0]), float(gt[-1, 0])], n_gt=len(gt),
               gt_path_m=float(np.linalg.norm(np.diff(gt[:, 1:4], axis=0), axis=1).sum()))
    json.dump(man, open(f"{a.out}/manifest.json", "w"), indent=1)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
