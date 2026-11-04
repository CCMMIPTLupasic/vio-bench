#!/usr/bin/env python3
"""Run VIGS-SLAM (mono camera + IMU; tracking only, no Gaussian mapping) on one rectified ROVER T265 sequence and write
TUM trajectories of the IMU frame, comparable with DBA-Fusion's traj_tum.txt.

  python run_vigs.py --vigs_root /path/VIGS-SLAM --asl_dir <undist> --out <dir> [--depth_npz d435i_on_t265.npz] [--end_s 60]

<undist> = tools/rover/undistort_asl.py output (640x480 pinhole, every 4th frame; file names = ns timestamps).
Upstream demo.py runs unchanged except for two inserted imports (vigs_rover_patch: stubs + the D435i variant).
Output in <out>: traj_tum.txt (= traj_full_beforeBA: online keyframes + upstream trajectory filler, no final BA; the
analogue of DBA-Fusion's output), traj_tum_afterBA.txt (after VIGS's final global BA), the raw traj_* files, kf_states.npz (keyframe t, T_WC,
velocity, gyro/acc bias, after the final BA),
log.txt, run_stats.json.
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
ANCHOR = "from vigs import VIGS"


def write_demo(root):
    src = open(os.path.join(root, "demo.py")).read()
    assert src.count(ANCHOR) == 1, "upstream demo.py changed"
    fin = 'print("Finished Processing, outputs in ", args.output)'
    assert src.count(fin) == 1, "upstream demo.py changed"
    src = (f"import sys as _s; _s.path.insert(0, {HERE!r}); import vigs_rover_patch  # noqa (stubs)\n"
           + src.replace(ANCHOR, ANCHOR + "\nvigs_rover_patch.apply()")
                .replace(fin, "vigs_rover_patch.dump_states(vigs, tstamps_full, args.output)\n    " + fin))
    dst = os.path.join(root, "demo_rover.py")
    open(dst, "w").write(src)
    return dst


def to_tum_imu(src, dst, Tcb):
    """VIGS writes T_WC as t tx ty tz qx qy qz qw; T_WB = T_WC @ T_CB."""
    d = np.loadtxt(src, ndmin=2)
    T = np.tile(np.eye(4), (len(d), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(d[:, 4:8]).as_matrix()
    T[:, :3, 3] = d[:, 1:4]
    T = T @ Tcb
    np.savetxt(dst, np.column_stack([d[:, 0], T[:, :3, 3], Rotation.from_matrix(T[:, :3, :3]).as_quat()]), fmt="%.9f")
    return len(d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vigs_root", required=True)
    ap.add_argument("--asl_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=os.path.join(CFG, "rover.yaml"))
    ap.add_argument("--calib", default=os.path.join(CFG, "calib_rover_t265.txt"))
    ap.add_argument("--depth_npz", default=None)
    ap.add_argument("--imu_init_after", type=int, default=20, help="--IMU_poseinit_after (EuRoC script: 20 keyframes)")
    ap.add_argument("--end_s", type=float, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cam_csv = os.path.join(a.asl_dir, "mav0", "cam0", "data.csv")
    t_cam = np.loadtxt(cam_csv, delimiter=",", dtype=str, comments="#", ndmin=2)[:, 0].astype(np.int64) * 1e-9
    n_in = int(np.searchsorted(t_cam, t_cam[0] + a.end_s)) if a.end_s else len(t_cam)
    env = dict(os.environ, VIGS_CAM_CSV=cam_csv, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONUNBUFFERED="1",
               TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")   # official checkpoints pickle argparse.Namespace (torch>=2.6 default)
    if a.depth_npz:
        env["VIGS_DEPTH_NPZ"] = a.depth_npz
    demo = write_demo(a.vigs_root)
    cmd = [sys.executable, "-u", demo, "--imagedir", os.path.join(a.asl_dir, "mav0", "cam0", "data"), "--calib", a.calib,
           "--config", a.config, "--imufile", os.path.join(a.asl_dir, "mav0", "imu0", "data.csv"),
           "--IMU_poseinit_after", str(a.imu_init_after), "--output", a.out, "--length", str(n_in)]
    print("$", " ".join(cmd), flush=True)
    t0 = time.time()
    with open(os.path.join(a.out, "log.txt"), "w") as lf:
        rc = subprocess.run(cmd, cwd=a.vigs_root, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    wall = time.time() - t0
    Tcb = np.array(yaml.safe_load(open(a.config))["IMU"]["Tcb_np"])
    stats = {"exit_code": rc, "wall_time_s": wall, "frames_in": n_in, "fps": n_in / wall if wall > 0 else None,
             "depth_npz": a.depth_npz, "imu_init_after_kf": a.imu_init_after}
    for src, dst in (("traj_full_beforeBA.txt", "traj_tum.txt"), ("traj_full_afterBA.txt", "traj_tum_afterBA.txt"),
                     ("traj_kf_beforeBA.txt", "traj_tum_kf.txt")):
        p = os.path.join(a.out, src)
        if os.path.exists(p) and os.path.getsize(p):
            stats["poses_" + dst[:-4]] = to_tum_imu(p, os.path.join(a.out, dst), Tcb)
    log = open(os.path.join(a.out, "log.txt"), errors="replace").read()
    scales = [float(l.split(":")[-1]) for l in log.splitlines() if l.startswith("[INFO] Rescaling to Metric Scale:")]
    stats["imu_init_rescale"] = scales
    json.dump(stats, open(os.path.join(a.out, "run_stats.json"), "w"), indent=1)
    print(json.dumps(stats), flush=True)
    if rc:
        print("".join(log.splitlines(True)[-40:]), flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
