"""Hypothesis 5a: feed-forward 3D (VGGT) + IMU linear alignment as a VI initializer, evaluated on ROVER init windows.

Idea of FF-VIO-Init (arXiv 2605.17327): replace feature-based up-to-scale SfM by a feed-forward 3D model and solve the
VINS-style linear alignment for scale s, velocities and gravity. Their code is an OpenVINS/ROS fork with point-cloud +
track constraints; here the same information enters through VGGT's up-to-scale camera poses of the window:

  world = VGGT frame of the first image; body (T265 IMU) pose  p_b,k = s c_k + R_wc,k t_cb,   R_wb,k = R_wc,k R_cb
  alpha_k = R_wb,k^T (p_b,k+1 - p_b,k - v_k dt - 1/2 g dt^2)      (preintegrated position, gyro bias from the static start)
  beta_k  = R_wb,k^T (v_k+1 - v_k - g dt)                           (preintegrated velocity)
  unknowns s, g (world), v_k (world): linear least squares, then refinement with |g| = 9.81 (scipy least_squares).
  sigma_s: 1-sigma of s from the Gauss-Newton covariance (residual-scaled) = how well the window constrains the scale.

Metric check against GT (prism, position only): ratio = |prism displacement over the window, estimated| / |same, GT|.
ratio = 1 is a correct metric scale; the DBA-Fusion init on park had ~0.3.

  python vggt_vi_init.py --seqdir data/rover/park_2023-07-31 --undist /tmp/undist/park_2023-07-31 --calib data/rover/calib_t265.yaml
      --starts 6:36:1 --lengths 1.2,3,6 --out results/ff_init/park.csv
"""
import argparse
import csv
import os

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

G = 9.81


def load_imu(path):
    d = np.loadtxt(path, delimiter=",", comments="#")
    return d[:, 0] * 1e-9, d[:, 1:4], d[:, 4:7]          # t, gyro rad/s, acc m/s^2 (T265 IMU frame)


def preintegrate(t_imu, w, a, t0, t1, bg):
    """alpha, beta, dR of the body frame at t0, gyro bias bg removed (accel bias neglected), simple Euler on IMU samples."""
    m = (t_imu > t0) & (t_imu < t1)
    ts = np.r_[t0, t_imu[m], t1]
    ws = np.stack([np.interp(ts, t_imu, w[:, i]) for i in range(3)], 1)
    as_ = np.stack([np.interp(ts, t_imu, a[:, i]) for i in range(3)], 1)
    R = np.eye(3)
    alpha = np.zeros(3)
    beta = np.zeros(3)
    for k in range(len(ts) - 1):
        dt = ts[k + 1] - ts[k]
        wm = 0.5 * (ws[k] + ws[k + 1]) - bg
        R1 = R @ Rotation.from_rotvec(wm * dt).as_matrix()
        acc = 0.5 * (R @ as_[k] + R1 @ as_[k + 1])
        alpha += beta * dt + 0.5 * acc * dt * dt
        beta += acc * dt
        R = R1
    return alpha, beta, R


def align(c, R_wc, t_cb, R_cb, pre, dts, g_init_dir=None):
    """Solve s, g, v_k. c: (N,3) up-to-scale camera centres, R_wc: (N,3,3). Returns dict."""
    N = len(c)
    R_wb = R_wc @ R_cb
    nx = 1 + 3 + 3 * N
    rows, rhs = [], []
    for k in range(N - 1):
        dt = dts[k]
        Rt = R_wb[k].T
        al, be, _ = pre[k]
        A = np.zeros((3, nx)); A[:, 0] = Rt @ (c[k + 1] - c[k]); A[:, 1:4] = -0.5 * dt * dt * Rt; A[:, 4 + 3 * k:7 + 3 * k] = -dt * Rt
        rows.append(A); rhs.append(al - Rt @ (R_wc[k + 1] @ t_cb - R_wc[k] @ t_cb))
        B = np.zeros((3, nx)); B[:, 1:4] = -dt * Rt; B[:, 4 + 3 * k:7 + 3 * k] = -Rt; B[:, 7 + 3 * k:10 + 3 * k] = Rt
        rows.append(B); rhs.append(be)
    A = np.vstack(rows); b = np.concatenate(rhs)
    x_lin, *_ = np.linalg.lstsq(A, b, rcond=None)
    g_lin = x_lin[1:4]

    def unpack(z):
        s, th, ph = z[0], z[1], z[2]
        gdir = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        x = np.concatenate([[s], G * gdir, z[3:]])
        return x

    gd = g_lin / (np.linalg.norm(g_lin) + 1e-12) if g_init_dir is None else g_init_dir
    z0 = np.concatenate([[x_lin[0]], [np.arccos(np.clip(gd[2], -1, 1)), np.arctan2(gd[1], gd[0])], x_lin[4:]])
    sol = least_squares(lambda z: A @ unpack(z) - b, z0, method="lm")
    J = sol.jac
    dof = max(len(b) - len(z0), 1)
    sig2 = 2 * sol.cost / dof
    try:
        cov = np.linalg.inv(J.T @ J) * sig2
        sigma_s = float(np.sqrt(max(cov[0, 0], 0)))
    except np.linalg.LinAlgError:
        sigma_s = float("nan")
    x = unpack(sol.x)
    return {"s": float(x[0]), "s_lin": float(x_lin[0]), "g_lin_norm": float(np.linalg.norm(g_lin)), "sigma_s": sigma_s,
            "cond": float(np.linalg.cond(A)), "g": x[1:4], "v": x[4:].reshape(N, 3)}


class VGGTPoses:
    def __init__(self, device="cuda"):
        import torch
        from vggt.models.vggt import VGGT
        self.torch = torch
        self.model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        self.device = device

    def __call__(self, paths):
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        torch = self.torch
        imgs = load_and_preprocess_images(paths).to(self.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
            agg, ps_idx = self.model.aggregator(imgs[None])
            pose_enc = self.model.camera_head(agg)[-1]
        ext, _ = pose_encoding_to_extri_intri(pose_enc, imgs.shape[-2:])
        E = ext[0].float().cpu().numpy()                      # (S,3,4) camera-from-world, OpenCV
        R_cw, t_cw = E[:, :, :3], E[:, :, 3]
        R_wc = np.transpose(R_cw, (0, 2, 1))
        c = -np.einsum("nij,nj->ni", R_wc, t_cw)
        return c, R_wc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seqdir", required=True, help="data/rover/<seq> (asl/mav0/imu0, gt_tum.txt)")
    ap.add_argument("--undist", required=True, help="rectified ASL dir (undistort_asl.py output) with mav0/cam0")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--starts", default="6:36:1", help="window start times after the first frame, a:b:step [s]")
    ap.add_argument("--lengths", default="1.2,3,6")
    ap.add_argument("--rate", default="1.2:10,3:10,6:5", help="frames per second used inside a window, per length")
    ap.add_argument("--static-s", type=float, default=4.0, help="gyro bias from the first N seconds (robot standing)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cal = yaml.safe_load(open(a.calib))
    T_ic = np.array(cal["cam0"]["T_imu_cam"], float)            # p_imu = T_ic p_cam
    T_ci = np.linalg.inv(T_ic)
    R_cb, t_cb = T_ic[:3, :3], T_ci[:3, 3]                    # cam->body rotation; body origin in cam frame
    lever = np.array(cal["prism"]["position_in_imu"], float)

    t_imu, w, acc = load_imu(os.path.join(a.seqdir, "asl", "mav0", "imu0", "data.csv"))
    gt = np.loadtxt(os.path.join(a.seqdir, "gt_tum.txt"))
    rows = np.loadtxt(os.path.join(a.undist, "mav0", "cam0", "data.csv"), delimiter=",", dtype=str, comments="#")
    cam_t = rows[:, 0].astype(np.int64) * 1e-9
    paths = [os.path.join(a.undist, "mav0", "cam0", "data", f.strip()) for f in rows[:, 1]]
    t_first = cam_t[0]
    bg = w[(t_imu > t_first) & (t_imu < t_first + a.static_s)].mean(0)
    rate = {float(k): float(v) for k, v in (x.split(":") for x in a.rate.split(","))}
    s0, s1, st = (float(x) for x in a.starts.split(":"))
    model = VGGTPoses()

    def gt_at(t):
        return np.array([np.interp(t, gt[:, 0], gt[:, i]) for i in (1, 2, 3)])

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["start_s", "length_s", "n_frames", "s", "s_lin", "sigma_s_rel", "g_lin_norm", "cond", "disp_est_m", "disp_gt_m",
                     "ratio", "gt_speed_mps", "gt_dspeed_mps", "acc_excitation"])
        for L in (float(x) for x in a.lengths.split(",")):
            for t0 in np.arange(s0, s1 + 1e-9, st):
                ta, tb = t_first + t0, t_first + t0 + L
                want = np.arange(ta, tb + 1e-6, 1.0 / rate[L])
                idx = np.unique([int(np.argmin(np.abs(cam_t - t))) for t in want])
                if len(idx) < 3 or cam_t[idx[-1]] > gt[-1, 0]:
                    continue
                c, R_wc = model([paths[i] for i in idx])
                ts = cam_t[idx]
                pre = [preintegrate(t_imu, w, acc, ts[k], ts[k + 1], bg) for k in range(len(idx) - 1)]
                r = align(c, R_wc, t_cb, R_cb, pre, np.diff(ts))
                R_wb = R_wc @ R_cb
                p_b = r["s"] * c + np.einsum("nij,j->ni", R_wc, t_cb)
                prism = p_b + np.einsum("nij,j->ni", R_wb, lever)
                d_est = float(np.linalg.norm(prism[-1] - prism[0]))
                d_gt = float(np.linalg.norm(gt_at(ts[-1]) - gt_at(ts[0])))
                v_a = np.linalg.norm(gt_at(ts[0] + 0.5) - gt_at(ts[0] - 0.5))
                v_b = np.linalg.norm(gt_at(ts[-1] + 0.5) - gt_at(ts[-1] - 0.5))
                m = (t_imu >= ts[0]) & (t_imu <= ts[-1])
                exc = float(np.linalg.norm(acc[m] - acc[m].mean(0), axis=1).std())
                wr.writerow([round(t0, 2), L, len(idx), r["s"], r["s_lin"], r["sigma_s"] / max(abs(r["s"]), 1e-9), r["g_lin_norm"],
                             r["cond"], d_est, d_gt, d_est / max(d_gt, 1e-6), d_gt / (ts[-1] - ts[0]), v_b - v_a, exc])
                f.flush()
                print(f"L={L:4.1f} t0={t0:5.1f} n={len(idx):2d} ratio={d_est / max(d_gt, 1e-6):6.2f} "
                      f"sigma_s/s={r['sigma_s'] / max(abs(r['s']), 1e-9):6.2f} |g_lin|={r['g_lin_norm']:5.2f} v_gt={d_gt / (ts[-1] - ts[0]):.2f}", flush=True)


if __name__ == "__main__":
    main()
