"""FinnForest (Tampere, car on forest roads, rectified stereo, no IMU) -> rectified ASL for DBA-Fusion / ORB-SLAM3 stereo.

Input: one sequence zip of the rectified 8 Hz release (e.g. S03_8HZ_summer_seq3_shortOdomSeq.zip: <seq>/images_cam2_*/,
<seq>/images_cam3_*/, a few .txt, one .yaml) and the KITTI-style GT of the same rate (GT_8n7Hz/GT_<seq>.txt, one 3x4 pose
of the left camera per frame). Cameras 2 (left) and 3 (right) form the summer stereo pair (Calib_Summer_23.yaml, baseline
~0.20 m, translation in mm, K already in the generic [fx 0 cx; 0 fy cy; 0 0 1] form, MATLAB 1-based principal point).

Output (<out>):
  asl/mav0/cam0|cam1/data/<ns>.png   grayscale, downscaled to --width (1920x1200 -> 640x400); ORB-SLAM3 EuRoC loaders need
                                     <timestamp>.png names
  asl/mav0/imu0/data.csv             PLACEHOLDER (zero gyro, gravity on z): FinnForest has no IMU; DBA-Fusion's frontend
                                     indexes all_imu even with dbaf.visual_only=1. Never use it for inertial runs.
  asl/intrinsics.yaml                rectified pinhole K, baseline_m, T_imu_rect = I (body = left camera)
  asl/dbafusion_rect.yaml            methods/dbafusion/configs/rover_t265.yaml with this camera, stride 1, visual_only 1
  gt_tum.txt                         left-camera poses (TUM, s), so no lever arm
  manifest.json                      what was found (time source, sizes, rates), for the report
"""
import argparse
import json
import os
import re
import zipfile

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def read_times(zf, names, n, times40):
    """Frame times (s) for n frames: a .txt inside the zip with n rows ('sec nsec' or 'sec'), else every 5th 40 Hz GT time."""
    for nm in names:
        if not nm.lower().endswith(".txt"):
            continue
        rows = [l.split() for l in zf.read(nm).decode(errors="replace").splitlines() if l.strip()]
        try:
            vals = np.array([[float(x) for x in r] for r in rows])
        except ValueError:
            print(f"times: {nm}: not numeric ({rows[0][:4] if rows else ''})", flush=True)
            continue
        print(f"times: {nm}: {vals.shape}, first {vals[0].tolist() if len(vals) else ''}", flush=True)
        if len(vals) != n:
            continue
        t = vals[:, 0] + vals[:, 1] * 1e-9 if vals.shape[1] == 2 else vals[:, 0]
        if np.all(np.diff(t) > 0):
            return t - t[0], nm
    if times40 is not None:
        t40 = np.loadtxt(times40)
        if len(t40) == 5 * n:
            return t40[::5] - t40[0], f"{os.path.basename(times40)}[::5]"
    raise SystemExit(f"no time source with {n} rows (zip txt files: {[x for x in names if x.endswith('.txt')]})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True); ap.add_argument("--gt", required=True)
    ap.add_argument("--calib", required=True, help="Calib_Summer_23.yaml (used when the zip has no calibration yaml)")
    ap.add_argument("--times40", default=None, help="GT_40n20Hz/times_<seq>.txt fallback for the frame times")
    ap.add_argument("--defaults", required=True, help="methods/dbafusion/configs/rover_t265.yaml")
    ap.add_argument("--out", required=True); ap.add_argument("--width", type=int, default=640)
    a = ap.parse_args()
    zf = zipfile.ZipFile(a.zip)
    names = zf.namelist()
    dirs = sorted({os.path.dirname(x) for x in names if x.lower().endswith(".png")})
    print("image dirs:", dirs, flush=True)
    left = [d for d in dirs if "cam2" in d]
    right = [d for d in dirs if "cam3" in d]
    assert len(left) == 1 and len(right) == 1, f"expected one cam2 and one cam3 image dir, got {dirs}"
    num = lambda s: int(re.findall(r"\d+", os.path.basename(s))[-1])
    imgs = {k: sorted([x for x in names if os.path.dirname(x) == d[0] and x.lower().endswith(".png")], key=num)
            for k, d in (("cam0", left), ("cam1", right))}
    n = len(imgs["cam0"])
    print(f"left {n} / right {len(imgs['cam1'])} frames; first {imgs['cam0'][:2]}, last {imgs['cam0'][-1]}", flush=True)
    assert n == len(imgs["cam1"]), "left/right frame counts differ"
    gt = np.loadtxt(a.gt)
    assert gt.shape == (n, 12), f"GT {gt.shape} vs {n} frames"
    t, tsrc = read_times(zf, names, n, a.times40)

    cal_in_zip = [x for x in names if x.lower().endswith(".yaml")]
    cal = None
    for x in cal_in_zip:
        c = yaml.safe_load(zf.read(x))
        print(f"calib in zip: {x}: {c}", flush=True)
        if isinstance(c, dict) and "K1" in c and "T" in c:
            cal, csrc = c, x
    if cal is None:
        cal, csrc = yaml.safe_load(open(a.calib)), a.calib
    K1 = np.array(cal["K1"], dtype=float)
    T = np.array(cal["T"], dtype=float)
    base = abs(T[0, 3]) / (1000.0 if abs(T[0, 3]) > 10 else 1.0)      # mm in the release yaml
    img0 = cv2.imdecode(np.frombuffer(zf.read(imgs["cam0"][0]), np.uint8), cv2.IMREAD_GRAYSCALE)
    H0, W0 = img0.shape
    s = a.width / W0
    W, H = a.width, int(round(H0 * s))
    fx, fy = K1[0, 0] * s, K1[1, 1] * s
    cx, cy = (K1[0, 2] - 1 + 0.5) * s - 0.5, (K1[1, 2] - 1 + 0.5) * s - 0.5    # MATLAB 1-based -> 0-based, then scale
    print(f"source {W0}x{H0} -> {W}x{H}; fx {fx:.2f} cx {cx:.2f} cy {cy:.2f}; baseline {base:.4f} m (calib {csrc})", flush=True)

    asl = f"{a.out}/asl"
    ns = (1_000_000_000 + np.round(t * 1e9)).astype(np.int64)            # synthetic epoch 1 s: positive, monotonic
    for k in ("cam0", "cam1"):
        os.makedirs(f"{asl}/mav0/{k}/data", exist_ok=True)
        for i, (nm, tt) in enumerate(zip(imgs[k], ns)):
            im = cv2.imdecode(np.frombuffer(zf.read(nm), np.uint8), cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(f"{asl}/mav0/{k}/data/{tt}.png", cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA))
            if i % 500 == 0:
                print(f"{k}: {i}/{n}", flush=True)
        open(f"{asl}/mav0/{k}/data.csv", "w").write("#timestamp [ns],filename\n" + "".join(f"{x},{x}.png\n" for x in ns))
    os.makedirs(f"{asl}/mav0/imu0", exist_ok=True)
    ti = np.arange(ns[0] - 1_000_000_000, ns[-1] + 1_000_000_000, 5_000_000)
    with open(f"{asl}/mav0/imu0/data.csv", "w") as f:
        f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
                "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
        f.writelines(f"{x},0,0,0,0,0,9.81\n" for x in ti)
    open(f"{asl}/mav0/imu0/README", "w").write("PLACEHOLDER: FinnForest has no IMU. Only for dbaf.visual_only=1.\n")
    info = dict(model="pinhole", width=W, height=H, fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy), distortion=[0, 0, 0, 0],
                baseline_m=float(base), T_imu_rect=np.eye(4).tolist(),
                note="FinnForest rectified release (tools/finnforest/finnforest_to_asl.py); body = left camera, no IMU")
    yaml.safe_dump(info, open(f"{asl}/intrinsics.yaml", "w"))
    cfg = yaml.safe_load(open(a.defaults))
    cfg["dataset"] = "finnforest"
    cfg["camera"] = dict(model="none", fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy), distortion=[0.0] * 4, width=W, height=H)
    cfg["T_imu_cam"] = [float(x) for x in np.eye(4).ravel()]
    cfg["imu"]["rate_hz"] = 200
    cfg["imu"]["gyro_unit"] = "rad_s"
    cfg["stride"] = 1
    cfg["dbaf"]["visual_only"] = 1
    yaml.safe_dump(cfg, open(f"{asl}/dbafusion_rect.yaml", "w"), sort_keys=False)

    P = gt.reshape(n, 3, 4)
    q = Rotation.from_matrix(P[:, :, :3]).as_quat()                   # x y z w
    np.savetxt(f"{a.out}/gt_tum.txt", np.column_stack([ns * 1e-9, P[:, :, 3], q]), fmt="%.9f")
    path = float(np.linalg.norm(np.diff(P[:, :, 3], axis=0), axis=1).sum())
    man = dict(dataset="finnforest", seq=os.path.basename(a.zip), frames=n, src_size=[W0, H0], size=[W, H], fx=float(fx),
               baseline_m=float(base), calib=csrc, times=tsrc, duration_s=float(t[-1]), cam_rate_hz=float((n - 1) / t[-1]),
               gt_path_m=path, imu="none (placeholder imu0 for the DBA-Fusion runner only)")
    json.dump(man, open(f"{a.out}/manifest.json", "w"), indent=1)
    print("manifest", json.dumps(man), flush=True)


if __name__ == "__main__":
    main()
