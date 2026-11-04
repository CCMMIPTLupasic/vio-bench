#!/usr/bin/env python3
"""Run MASt3R-Fusion (mono camera + IMU, real-time VIO part = upstream main.py, no loop closure) on one rectified
ROVER T265 sequence and write a TUM trajectory of the IMU frame, comparable with DBA-Fusion's traj_tum.txt.

  python run_m3f.py --m3f_root /path/MASt3R-Fusion --asl_dir <undist> --out <dir> [--depth_npz d435i_on_t265.npz]
                    [--depth_until_s 30] [--fix_scale] [--end_s 60]

<undist> = tools/rover/undistort_asl.py output (640x480 pinhole, every 4th frame), with mav0/cam0/sensor.yaml
(written here if missing). Output in <out>: raw_result.txt (upstream rows: t, T_WC as Sim3 t q s, bias, frame id,
keyframe flag), traj_tum.txt (t, T_WI), states.txt (newest keyframe v, scale, biases per row), log.txt, depth_scale.txt (with --depth_npz), run_stats.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(os.path.dirname(HERE), "configs")
VIZ_IMPORT = "from mast3r_fusion.visualization import WindowMsg, run_visualization"


def write_main(m3f_root):
    src = open(os.path.join(m3f_root, "main.py")).read()
    assert src.count(VIZ_IMPORT) == 1, "upstream main.py changed: viewer import not found"
    src = f"import sys as _s; _s.path.insert(0, {HERE!r}); import rover_patch  # noqa (stubs)\n" + src.replace(
        VIZ_IMPORT, "from rover_patch import WindowMsg, run_visualization, apply as _rover_apply\n_rover_apply()")
    dst = os.path.join(m3f_root, "main_rover.py")          # next to main.py: checkpoints/ and the local package resolve
    open(dst, "w").write(src)
    return dst


def to_tum(raw, out, Tic, init_keyframes=7):
    """Upstream rows -> TUM of the IMU frame. As upstream evaluation/evaluate_euroc.py: drop frames before the
    7th keyframe (VI init), keep the last estimate per timestamp (keyframe refinements overwrite)."""
    d = np.loadtxt(raw, ndmin=2)
    if len(d) == 0:
        return 0, None
    fid, kf = d[:, 15].astype(int), d[:, 16] > 0.5
    kfs = np.unique(fid[kf])
    start = int(kfs[init_keyframes - 1]) if len(kfs) >= init_keyframes else None
    if start is not None:
        d = d[fid >= start]
    last = {float(r[0]): r for r in d}
    d = np.array([last[t] for t in sorted(last)])
    T = np.tile(np.eye(4), (len(d), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(d[:, 4:8]).as_matrix()
    T[:, :3, 3] = d[:, 1:4]
    T = T @ np.linalg.inv(Tic)                             # T_WC -> T_WI (Tic = T_imu_cam)
    q = Rotation.from_matrix(T[:, :3, :3]).as_quat()
    np.savetxt(out, np.column_stack([d[:, 0], T[:, :3, 3], q]), fmt="%.9f")
    return len(d), start


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m3f_root", required=True)
    ap.add_argument("--asl_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=os.path.join(CFG, "base_rover.yaml"))
    ap.add_argument("--calib", default=os.path.join(CFG, "intrinsics_rover_t265.yaml"))
    ap.add_argument("--depth_npz", default=None)
    ap.add_argument("--depth_until_s", type=float, default=None)
    ap.add_argument("--fix_scale", action="store_true")
    ap.add_argument("--end_s", type=float, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    calib = yaml.safe_load(open(a.calib))
    cam_csv = os.path.join(a.asl_dir, "mav0", "cam0", "data.csv")
    sensor = os.path.join(a.asl_dir, "mav0", "cam0", "sensor.yaml")
    if not os.path.exists(sensor):
        yaml.safe_dump({"resolution": [calib["width"], calib["height"]], "intrinsics": calib["calibration"][:4],
                        "distortion_coefficients": calib["calibration"][4:]}, open(sensor, "w"))
    t_cam = np.loadtxt(cam_csv, delimiter=",", dtype=str, comments="#", ndmin=2)[:, 0].astype(np.int64) * 1e-9
    end = ["--end_at", str(int(np.searchsorted(t_cam, t_cam[0] + a.end_s)))] if a.end_s else []

    env = dict(os.environ, M3F_CAM_CSV=cam_csv, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONUNBUFFERED="1",
               TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")   # official checkpoints pickle argparse.Namespace (torch>=2.6 default)
    if a.depth_npz:
        env.update(M3F_DEPTH_NPZ=a.depth_npz, M3F_DEPTH_LOG=os.path.join(a.out, "depth_scale.txt"))
        if a.depth_until_s:
            env["M3F_DEPTH_UNTIL_S"] = str(a.depth_until_s)
    if a.fix_scale:
        env["M3F_FIX_SCALE"] = "1"
    env["M3F_STATES"] = os.path.join(a.out, "states.txt")
    main_py = write_main(a.m3f_root)
    raw = os.path.join(a.out, "raw_result.txt")
    cmd = [sys.executable, "-u", main_py, "--dataset", a.asl_dir, "--config", a.config, "--calib", a.calib,
           "--imu_path", os.path.join(a.asl_dir, "mav0", "imu0", "data.csv"), "--imu_dt", "0.0", "--result_path", raw,
           "--no-viz", "--save-as", os.path.basename(os.path.normpath(a.out))] + end
    print("$", " ".join(cmd), flush=True)
    t0 = time.time()
    with open(os.path.join(a.out, "log.txt"), "w") as lf:
        rc = subprocess.run(cmd, cwd=a.m3f_root, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    wall = time.time() - t0
    n_in = int(np.searchsorted(t_cam, t_cam[0] + a.end_s)) if a.end_s else len(t_cam)
    n_out, start = to_tum(raw, os.path.join(a.out, "traj_tum.txt"), np.array(calib["Tic"])) if os.path.exists(raw) else (0, None)
    log = open(os.path.join(a.out, "log.txt"), errors="replace").read()
    stats = {"exit_code": rc, "wall_time_s": wall, "frames_in": n_in, "fps": n_in / wall if wall > 0 else None,
             "poses_out": n_out, "vi_init_frame": start, "vi_init_s": float(t_cam[start] - t_cam[0]) if start is not None else None,
             "excitation_rejects": log.count("IMU excitation not enough"), "depth_npz": a.depth_npz,
             "depth_until_s": a.depth_until_s, "fix_scale": a.fix_scale}
    ds = os.path.join(a.out, "depth_scale.txt")
    if os.path.exists(ds):
        s = np.loadtxt(ds, ndmin=2)[:, 1]
        stats["depth_scale_median_p10_p90"] = [float(np.median(s)), float(np.percentile(s, 10)), float(np.percentile(s, 90))]
    json.dump(stats, open(os.path.join(a.out, "run_stats.json"), "w"), indent=1)
    print(json.dumps(stats), flush=True)
    if rc:
        print("".join(log.splitlines(True)[-40:]), flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
