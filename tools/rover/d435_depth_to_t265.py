#!/usr/bin/env python3
"""Project ROVER D435i depth into the rectified T265 cam0 image, on DBA-Fusion's 1/8 feature grid.

DBA-Fusion (like DROID-SLAM) takes an optional metric depth map per frame and samples it at depth[3::8, 3::8]
(one value per 8x8 cell of the network image) as a prior on the inverse depth (`disps_sens`). This tool writes, for
every T265 frame, that 1/8 grid: D435i depth -> 3D points in the D435i color camera -> T265 cam0 (chained through the
prism: p_t265 = inv(T_prism_cam0) T_prism_d435 p_d435) -> rectified pinhole of the DBA config (R = I, see
undistort_asl.py) -> resized/cropped network image (asl_to_dbafusion.target_size) -> per-cell median (>= --min-pts
points, depth in [--min-depth, --max-depth]); empty cells are 0 (= no prior).

Assumptions (checked on park, see --check): depth PNGs are uint16 mm registered to the D435i color camera (color
intrinsics from calib_d435i.yaml); D435i and T265 host clocks agree to ~10 ms (gyro cross-correlation), so the nearest
depth frame within --max-dt is used.

  pixi run python tools/rover/d435_depth_to_t265.py data/rover/park_2023-07-31 --config methods/dbafusion/configs/rover_t265.yaml
      [--stride 4] [--out data/rover/<seq>/d435i_on_t265.npz] [--check]

Output npz: t (s, T265 stamps), depth (N, H/8, W/8) float16 metres, grid_hw, image_hw, note.
"""
import argparse
import glob
import math
import os
import re

import cv2
import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def target_size(h0, w0, area=384 * 512):  # same rule as methods/dbafusion/scripts/asl_to_dbafusion.py
    h1 = int(h0 * math.sqrt(area / (h0 * w0)))
    w1 = int(w0 * math.sqrt(area / (h0 * w0)))
    return h1 - h1 % 8, w1 - w1 % 8, h1, w1


def depth_index(d):
    files = glob.glob(os.path.join(d, "*.png"))
    t = np.array([float(re.match(r"\d+\.\d+", os.path.basename(f)).group(0)) for f in files])
    o = np.argsort(t)
    return t[o], [files[i] for i in o]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seqdir")
    ap.add_argument("--config", default=os.path.join(ROOT, "methods", "dbafusion", "configs", "rover_t265.yaml"))
    ap.add_argument("--calib-t265", default=os.path.join(ROOT, "tools", "rover", "calib", "calib_t265.yaml"))
    ap.add_argument("--calib-d435", default=os.path.join(ROOT, "tools", "rover", "calib", "calib_d435i.yaml"),
                    help="ROVER calib_d435i.yaml (copied unchanged from calibration.zip)")
    ap.add_argument("--stride", type=int, default=None, help="T265 frame stride (default: config stride)")
    ap.add_argument("--min-depth", type=float, default=0.25)
    ap.add_argument("--max-depth", type=float, default=6.0)
    ap.add_argument("--min-pts", type=int, default=3)
    ap.add_argument("--max-dt", type=float, default=0.03)
    ap.add_argument("--pix-step", type=int, default=2, help="use every N-th depth pixel")
    ap.add_argument("--check", action="store_true", help="ground-plane normal (depth) vs gravity (T265 IMU, static start)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    stride = a.stride or cfg["stride"]
    cd = yaml.safe_load(open(a.calib_d435))
    ct = yaml.safe_load(open(a.calib_t265))
    T_prism_d = np.array(cd["Cam-To-Prism"], float)
    T_prism_t = np.array(ct["prism"]["T_prism_cam0"], float)
    T_t_d = np.linalg.inv(T_prism_t) @ T_prism_d
    fxd, fyd, cxd, cyd = cd["Cam_Intrinsics"]["intrinsics"]

    c = cfg["camera"]
    W0, H0 = int(c["width"]), int(c["height"])
    hc, wc, h1, w1 = target_size(H0, W0)
    sx, sy = w1 / W0, h1 / H0
    fx, fy, cx, cy = c["fx"] * sx, c["fy"] * sy, c["cx"] * sx, c["cy"] * sy
    gh, gw = hc // 8, wc // 8

    cams = np.loadtxt(os.path.join(a.seqdir, "asl", "mav0", "cam0", "data.csv"), delimiter=",", dtype=np.int64,
                      comments="#", usecols=[0], ndmin=2)[:, 0]
    t_cam = cams * 1e-9
    sel = np.arange(0, len(t_cam), stride)
    td, fd = depth_index(os.path.join(a.seqdir, "d435i_depth"))
    assert len(td), "no depth PNGs (run fetch_subset.py depth <seq>)"

    v, u = np.mgrid[0:480:a.pix_step, 0:640:a.pix_step]
    rays = np.stack([(u - cxd) / fxd, (v - cyd) / fyd, np.ones_like(u, float)], -1).reshape(-1, 3)
    vv = v.reshape(-1)
    out = np.zeros((len(sel), gh, gw), np.float16)
    stats = []
    for k, i in enumerate(sel):
        j = int(np.argmin(np.abs(td - t_cam[i])))
        if abs(td[j] - t_cam[i]) > a.max_dt:
            continue
        dm = cv2.imread(fd[j], cv2.IMREAD_UNCHANGED)[::a.pix_step, ::a.pix_step].reshape(-1).astype(np.float32) / 1000.0
        m = (dm >= a.min_depth) & (dm <= a.max_depth)
        P = rays[m] * dm[m, None]
        Q = P @ T_t_d[:3, :3].T + T_t_d[:3, 3]
        Q = Q[Q[:, 2] > 0.1]
        pu = fx * Q[:, 0] / Q[:, 2] + cx
        pv = fy * Q[:, 1] / Q[:, 2] + cy
        ok = (pu >= 0) & (pu < wc) & (pv >= 0) & (pv < hc)
        cell = (pv[ok] // 8).astype(np.int32) * gw + (pu[ok] // 8).astype(np.int32)
        z = Q[ok, 2]
        if len(z) == 0:
            continue
        o = np.lexsort((z, cell))
        cell, z = cell[o], z[o]
        starts = np.r_[0, np.flatnonzero(np.diff(cell)) + 1]
        counts = np.diff(np.r_[starts, len(cell)])
        med = z[starts + counts // 2]
        keep = counts >= a.min_pts
        g = np.zeros(gh * gw, np.float32)
        g[cell[starts[keep]]] = med[keep]
        out[k] = g.reshape(gh, gw)
        stats.append((g > 0).mean())
        if k % 500 == 0:
            print(f"  {k}/{len(sel)} frames, valid cells {stats[-1] * 100:.0f}%", flush=True)

    dst = a.out or os.path.join(a.seqdir, "d435i_on_t265.npz")
    np.savez_compressed(dst, t=t_cam[sel], depth=out, grid_hw=np.array([gh, gw]), image_hw=np.array([hc, wc]),
                        note="metres; 0 = no prior; DBA-Fusion samples a full-size map at [3::8,3::8] -> repeat 8x")
    filled = (out.reshape(len(sel), -1) > 0).any(1)
    print(f"wrote {dst}: {len(sel)} T265 frames (stride {stride}), {filled.mean() * 100:.1f}% with depth, "
          f"mean valid cells {np.mean(stats) * 100:.1f}% of {gh}x{gw}")

    if a.check:  # ground plane from projected depth (T265 frame) vs gravity from the static T265 IMU prefix
        imu = np.loadtxt(os.path.join(a.seqdir, "asl", "mav0", "imu0", "data.csv"), delimiter=",", comments="#")
        ti = imu[:, 0] * 1e-9
        st = (ti > t_cam[0] + 0.5) & (ti < t_cam[0] + 5)
        T_ic = np.array(ct["cam0"]["T_imu_cam"], float)
        up_c = T_ic[:3, :3].T @ imu[st, 4:7].mean(0)
        up_c /= np.linalg.norm(up_c)
        k = int(np.searchsorted(t_cam[sel], t_cam[0] + 1.0))
        gr = out[k].astype(np.float32)
        r, cc = np.nonzero(gr)
        lower = r > gh * 0.55
        z = gr[r, cc][lower]
        uu, vv2 = cc[lower] * 8 + 3.5, r[lower] * 8 + 3.5
        Pg = np.stack([(uu - cx) / fx * z, (vv2 - cy) / fy * z, z], 1)
        cen = Pg.mean(0)
        n = np.linalg.svd(Pg - cen)[2][-1]
        h = -n @ cen
        if h < 0:
            n, h = -n, -h
        ang = np.degrees(np.arccos(abs(n @ up_c)))
        print(f"check @ +1 s: {len(z)} ground cells, plane normal vs IMU gravity {ang:.1f} deg, T265 cam0 height {h:.3f} m")


if __name__ == "__main__":
    main()
