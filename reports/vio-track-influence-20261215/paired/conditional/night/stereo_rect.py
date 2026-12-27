#!/usr/bin/env python3
"""Stereo-rectify a converted M3ED sequence (tools/m3ed/m3ed_to_asl.py --right) for stereo DBA-Fusion.

Same geometry as tools/rover/rovercalib.stereo_rectified (Bouguet-style common frame, baseline on +x, both cameras share
one pinhole K), but for the OVC cameras of calib.yaml (pinhole + radtan or equidistant). The output is half resolution
(640x400 for 1280x800) with the native focal length halved and the principal point centred.

  python tools/m3ed/stereo_rect.py <seq_dir> --out <dir> [--stride N] [--scale 0.5]
Writes <out>/mav0/{cam0,cam1}/data/<ns>.png + data.csv, <out>/mav0/imu0/data.csv (copy),
<out>/intrinsics.yaml (fx fy cx cy width height, baseline_m, T_imu_rect, R_rect_cam0/1) and
<out>/dbafusion_rect.yaml = <seq_dir>/dbafusion.yaml with the rectified camera (model none) and T_imu_cam = T_imu_rect
(used for the mono variant on the rectified left image as well).
"""
import argparse
import os
import shutil

import cv2
import numpy as np
import yaml


def rect_geometry(cal, scale=0.5):
    T_i_c0, T_i_c1 = np.array(cal["T_imu_cam0"], float), np.array(cal["T_imu_cam1"], float)
    T_c1_c0 = np.linalg.inv(T_i_c1) @ T_i_c0                     # p_c1 = T p_c0
    R, t = T_c1_c0[:3, :3], T_c1_c0[:3, 3]
    c1 = -R.T @ t                                                # right camera centre in the left camera frame
    x = c1 / np.linalg.norm(c1)
    z_avg = np.array([0.0, 0.0, 1.0]) + R.T @ np.array([0.0, 0.0, 1.0])
    y = np.cross(z_avg, x); y /= np.linalg.norm(y)
    R0 = np.stack([x, y, np.cross(x, y)])
    R1 = R0 @ R.T
    w0, h0 = cal["cam0"]["resolution"]
    w, h = int(round(w0 * scale)), int(round(h0 * scale))
    fx0, fy0 = cal["cam0"]["intrinsics"][:2]
    f = 0.5 * (fx0 + fy0) * scale
    T_imu_rect = T_i_c0 @ np.block([[R0.T, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])
    return dict(R0=R0, R1=R1, baseline=float(np.linalg.norm(c1)), width=w, height=h, fx=float(f), fy=float(f),
                cx=(w - 1) / 2.0, cy=(h - 1) / 2.0, T_imu_rect=T_imu_rect)


def maps(cam, R, P, size):
    fx, fy, cx, cy = cam["intrinsics"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
    D = np.array(cam["distortion"], float)
    if cam.get("distortion_model", "radtan") == "equidistant":
        return cv2.fisheye.initUndistortRectifyMap(K, D, R, P, size, cv2.CV_16SC2)
    return cv2.initUndistortRectifyMap(K, D, R, P, size, cv2.CV_16SC2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq_dir"); ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=1); ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--defaults", default=None, help="config whose keys fill what <seq_dir>/dbafusion.yaml lacks (older conversions "
                    "predate backend_* etc.; m3ed_to_asl copies them from methods/dbafusion/configs/rover_t265.yaml)")
    a = ap.parse_args()
    cal = yaml.safe_load(open(f"{a.seq_dir}/calib.yaml"))
    g = rect_geometry(cal, a.scale)
    P = np.array([[g["fx"], 0, g["cx"]], [0, g["fy"], g["cy"]], [0, 0, 1]])
    size = (g["width"], g["height"])
    mp = {"cam0": maps(cal["cam0"], g["R0"], P, size), "cam1": maps(cal["cam1"], g["R1"], P, size)}
    mav = f"{a.seq_dir}/asl/mav0"
    rows = [l.strip().split(",") for l in open(f"{mav}/cam0/data.csv") if l.strip() and not l.startswith("#")]
    have1 = set(os.listdir(f"{mav}/cam1/data"))
    rows = [r for i, r in enumerate(rows) if i % a.stride == 0 and r[1] in have1]
    for k in mp:
        os.makedirs(f"{a.out}/mav0/{k}/data", exist_ok=True)
    for ns, fn in rows:
        for k, (m1, m2) in mp.items():
            img = cv2.imread(f"{mav}/{k}/data/{fn}", cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(f"{a.out}/mav0/{k}/data/{fn}", cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT))
    for k in mp:
        open(f"{a.out}/mav0/{k}/data.csv", "w").write("#timestamp [ns],filename\n" + "".join(f"{ns},{fn}\n" for ns, fn in rows))
    os.makedirs(f"{a.out}/mav0/imu0", exist_ok=True)
    shutil.copy(f"{mav}/imu0/data.csv", f"{a.out}/mav0/imu0/data.csv")
    info = dict(model="pinhole", width=g["width"], height=g["height"], fx=g["fx"], fy=g["fy"], cx=g["cx"], cy=g["cy"],
                distortion=[0, 0, 0, 0], baseline_m=g["baseline"], T_imu_rect=g["T_imu_rect"].tolist(),
                R_rect_cam0=g["R0"].tolist(), R_rect_cam1=g["R1"].tolist(),
                note="M3ED OVC stereo rectification (tools/m3ed/stereo_rect.py); camera frame = rect frame: use T_imu_rect")
    yaml.safe_dump(info, open(f"{a.out}/intrinsics.yaml", "w"))
    cfg = yaml.safe_load(open(f"{a.seq_dir}/dbafusion.yaml"))
    if a.defaults:
        def fill(d, ref, path=""):
            for k, v in ref.items():
                if k not in d:
                    d[k] = v
                    print(f"config: {path}{k} missing -> {v} (from {a.defaults})")
                elif isinstance(v, dict) and isinstance(d[k], dict):
                    fill(d[k], v, f"{path}{k}.")
        fill(cfg, yaml.safe_load(open(a.defaults)))
    cfg["camera"] = dict(model="none", fx=g["fx"], fy=g["fy"], cx=g["cx"], cy=g["cy"], distortion=[0.0] * 4,
                         width=g["width"], height=g["height"])
    cfg["T_imu_cam"] = [float(x) for x in g["T_imu_rect"].ravel()]
    cfg["stride"] = 1                                   # frames already strided here
    yaml.safe_dump(cfg, open(f"{a.out}/dbafusion_rect.yaml", "w"), sort_keys=False)
    rot = lambda R: np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    print(f"rectified {len(rows)} pairs -> {a.out}: {size[0]}x{size[1]}, f {g['fx']:.1f}, baseline {g['baseline']:.4f} m, "
          f"rect rotations {rot(g['R0']):.2f} / {rot(g['R1']):.2f} deg")


if __name__ == "__main__":
    main()
