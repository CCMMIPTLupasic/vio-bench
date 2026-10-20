#!/usr/bin/env python3
"""Render a ROVER sequence as a video: T265 left fisheye frame + top-down map (GT vs. an estimate).

Left panel: raw cam0 frame with a heading-up "radar" inset (robot-centred, last metres of both paths).
Right panel: top view of the whole GT path (grey), GT travelled so far (green), estimate so far (orange),
current positions, estimate heading, HUD (time, GT speed, current position error).

The estimate is aligned exactly as eval/evaluate.py does for ROVER: IMU pose moved to the prism
(p + R t, t = prism.position_in_imu), interpolated at GT timestamps, one SE(3) Umeyama alignment (--sim3 for scale).

  pixi run python tools/rover/render_video.py garden_small_2024-05-29_1 [--est results/dbafusion/rover/<seq>/traj_tum.txt]
      [--label DBA-Fusion] [--fps 30] [--stride 1] [--out results/videos/<seq>.mp4]
"""
import argparse
import os
import sys

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# BGR
C_BG, C_GRID, C_GT_ALL, C_GT, C_EST, C_TXT = (24, 22, 20), (52, 48, 44), (95, 95, 95), (90, 200, 90), (40, 150, 255), (235, 235, 235)


def load_tum(path):
    d = np.loadtxt(path, comments="#")
    return d[:, 0], d[:, 1:4], d[:, 4:8]  # t, xyz, qxyzw


def umeyama(src, dst, with_scale=False):
    """dst ~ s R src + t (least squares)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / xs.var(0).sum() if with_scale else 1.0
    return R, mu_d - s * R @ mu_s, s


def interp_pos(t_src, p_src, t_q, max_gap):
    """Linear interpolation of positions; NaN outside the source or inside gaps > max_gap."""
    i1 = np.clip(np.searchsorted(t_src, t_q), 1, len(t_src) - 1)
    i0 = i1 - 1
    w = ((t_q - t_src[i0]) / np.maximum(t_src[i1] - t_src[i0], 1e-9))[:, None]
    p = (1 - w) * p_src[i0] + w * p_src[i1]
    bad = (t_q < t_src[0]) | (t_q > t_src[-1]) | ((t_src[i1] - t_src[i0]) > max_gap)
    p[bad] = np.nan
    return p


def nearest_idx(t_src, t_q):
    i = np.clip(np.searchsorted(t_src, t_q), 1, len(t_src) - 1)
    return np.where(np.abs(t_src[i - 1] - t_q) < np.abs(t_src[i] - t_q), i - 1, i)


def align_estimate(gt_t, gt_p, est_t, est_p, est_q, lever, sim3, max_gap=0.5):
    R_est = Rotation.from_quat(est_q)
    p_prism = est_p + R_est.apply(lever)
    ok = (gt_t >= est_t[0]) & (gt_t <= est_t[-1])
    q = interp_pos(est_t, p_prism, gt_t[ok], max_gap)
    m = ~np.isnan(q[:, 0])
    R, t, s = umeyama(q[m], gt_p[ok][m], sim3)
    p_al = s * p_prism @ R.T + t
    fwd = (Rotation.from_matrix(R) * R_est).apply([0.0, 0.0, 1.0])  # T265 IMU frame: z forward
    err = np.linalg.norm(gt_p[ok][m] - (s * q[m] @ R.T + t), axis=1)
    return p_al, fwd, s, float(np.sqrt(np.mean(err ** 2)))


class MapView:
    def __init__(self, xy_all, size, margin=40, top=70):
        lo, hi = np.nanmin(xy_all, 0), np.nanmax(xy_all, 0)
        span = max(hi - lo) * 1.06 + 1e-6
        self.size, self.top = size, top
        self.scale = (size - 2 * margin - top) / span
        self.c = (lo + hi) / 2
        self.o = np.array([size / 2, top + (size - top) / 2])

    def px(self, xy):
        q = (np.asarray(xy) - self.c) * self.scale
        return np.stack([self.o[0] + q[..., 0], self.o[1] - q[..., 1]], -1)

    def background(self):
        img = np.full((self.size, self.size, 3), C_BG, np.uint8)
        step = next(s for s in (1, 2, 5, 10, 20, 50, 100) if s * self.scale >= 45)
        x0, y0 = self.c - (self.size / 2) / self.scale
        x1, y1 = self.c + (self.size / 2) / self.scale
        for gx in np.arange(np.floor(x0 / step) * step, x1, step):
            u = int(round(self.px([gx, 0])[0])); cv2.line(img, (u, self.top), (u, self.size), C_GRID, 1)
        for gy in np.arange(np.floor(y0 / step) * step, y1, step):
            v = int(round(self.px([0, gy])[1]))
            if v >= self.top: cv2.line(img, (0, v), (self.size, v), C_GRID, 1)
        # scale bar
        L = step * self.scale
        y = self.size - 22
        cv2.line(img, (20, y), (int(20 + L), y), C_TXT, 2)
        cv2.putText(img, f"{step:g} m", (int(26 + L), y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_TXT, 1, cv2.LINE_AA)
        return img


def polyline(img, pts, color, thick):
    pts = pts[~np.isnan(pts[:, 0])]
    if len(pts) >= 2:
        cv2.polylines(img, [np.round(pts * 16).astype(np.int32)], False, color, thick, cv2.LINE_AA, shift=4)


def dot(img, p, color, r):
    if not np.isnan(p[0]):
        cv2.circle(img, tuple(np.round(p * 16).astype(int)), r * 16, color, -1, cv2.LINE_AA, shift=4)


def text(img, s, org, scale=0.6, color=C_TXT, thick=1, box=False):
    if box:  # dark plate behind the text (for the camera image)
        (w, h), b = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        x, y = org
        roi = img[max(y - h - 6, 0): y + b + 4, max(x - 6, 0): x + w + 6]
        roi[:] = (roi * 0.35).astype(np.uint8)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def radar(gt_hist, est_hist, center, fwd_xy, radius_m=12.0, size=250):
    """Heading-up local view centred on `center` (world xy)."""
    img = np.full((size, size, 3), C_BG, np.uint8)
    cx = size / 2
    k = (size / 2 - 8) / radius_m
    for r in (5, 10):
        cv2.circle(img, (int(cx), int(cx)), int(r * k), C_GRID, 1, cv2.LINE_AA)
    cv2.line(img, (int(cx), 0), (int(cx), size), C_GRID, 1)
    cv2.line(img, (0, int(cx)), (size, int(cx)), C_GRID, 1)
    yaw = np.arctan2(fwd_xy[1], fwd_xy[0]) if np.all(np.isfinite(fwd_xy)) else np.pi / 2
    a = np.pi / 2 - yaw  # rotate so heading points up
    Rz = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    def tr(xy):
        q = (xy - center) @ Rz.T * k
        return np.stack([cx + q[:, 0], cx - q[:, 1]], -1)
    polyline(img, tr(gt_hist), C_GT, 2)
    polyline(img, tr(est_hist), C_EST, 2)
    tri = np.array([[cx, cx - 11], [cx - 7, cx + 7], [cx + 7, cx + 7]], np.int32)
    cv2.fillPoly(img, [tri], C_EST, cv2.LINE_AA)
    cv2.circle(img, (int(cx), int(cx)), int(radius_m * k), (80, 80, 80), 1, cv2.LINE_AA)
    text(img, f"{radius_m:g} m, heading up", (8, size - 10), 0.42)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seq")
    ap.add_argument("--data-root", default=os.path.join(ROOT, "data", "rover"))
    ap.add_argument("--est", default=None, help="TUM trajectory (IMU pose); default results/dbafusion/rover/<seq>/traj_tum.txt")
    ap.add_argument("--label", default="DBA-Fusion")
    ap.add_argument("--fps", type=float, default=30.0, help="output fps (camera is 30 Hz)")
    ap.add_argument("--stride", type=int, default=1, help="use every N-th camera frame")
    ap.add_argument("--sim3", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    sd = os.path.join(a.data_root, a.seq)
    est_path = a.est or os.path.join(ROOT, "results", "dbafusion", "rover", a.seq, "traj_tum.txt")
    out = a.out or os.path.join(ROOT, "results", "videos", f"{a.seq}.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    lever = np.array(yaml.safe_load(open(os.path.join(a.data_root, "calib_t265.yaml")))["prism"]["position_in_imu"])

    gt_t, gt_p, _ = load_tum(os.path.join(sd, "gt_tum.txt"))
    est_t, est_p, est_q = load_tum(est_path)
    cams = np.loadtxt(os.path.join(sd, "asl", "mav0", "cam0", "data.csv"), delimiter=",", dtype=np.int64, comments="#", usecols=[0], ndmin=2)
    cam_t = cams[:, 0] * 1e-9
    frames = np.arange(0, len(cam_t), a.stride)[: a.max_frames]

    est_al, est_fwd, s, ape = align_estimate(gt_t, gt_p, est_t, est_p, est_q, lever, a.sim3)
    print(f"{a.seq}: {len(cam_t)} frames, GT {len(gt_t)} pts ({len(gt_t) / (gt_t[-1] - gt_t[0]):.2f} Hz), "
          f"est {len(est_t)} poses from t+{est_t[0] - cam_t[0]:.1f} s, APE({'Sim3' if a.sim3 else 'SE3'}) {ape:.2f} m, s={s:.3f}")

    # per-frame states
    gt_f = interp_pos(gt_t, gt_p, cam_t, max_gap=3.0)
    ok_est = (cam_t >= est_t[0]) & (cam_t <= est_t[-1] + 0.1)
    ie = nearest_idx(est_t, cam_t)
    est_f = np.where(ok_est[:, None], est_al[ie], np.nan)
    fwd_f = np.where(ok_est[:, None], est_fwd[ie], np.nan)
    # GT speed (smoothed over +-1 s)
    gt_v = np.full(len(cam_t), np.nan)
    p_a, p_b = interp_pos(gt_t, gt_p, cam_t - 1, 3.0), interp_pos(gt_t, gt_p, cam_t + 1, 3.0)
    gt_v[:] = np.linalg.norm((p_b - p_a)[:, :2], axis=1) / 2.0

    H = 800
    # map extent: GT bbox, grown to include the estimate but at most 40% of the GT span per side
    lo, hi = gt_p[:, :2].min(0), gt_p[:, :2].max(0)
    pad = 0.4 * (hi - lo).max()
    e = est_al[:, :2]
    mv = MapView(np.vstack([gt_p[:, :2], np.clip(e.min(0), lo - pad, lo), np.clip(e.max(0), hi, hi + pad)]), H)
    bg = mv.background()
    polyline(bg, mv.px(gt_p[:, :2]), C_GT_ALL, 2)
    gt_px, est_px = mv.px(gt_f[:, :2]), mv.px(est_f[:, :2])

    cam_w = int(round(848 * H / 800))
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"avc1"), a.fps, (cam_w + H, H))
    if not vw.isOpened():
        sys.exit("cannot open video writer (avc1)")
    title = a.seq
    trail_s = 25.0  # radar trail length
    for n, i in enumerate(frames):
        im = cv2.imread(os.path.join(sd, "asl", "mav0", "cam0", "data", f"{cams[i, 0]}.png"), cv2.IMREAD_GRAYSCALE)
        cam = cv2.cvtColor(cv2.resize(im, (cam_w, H)) if cam_w != im.shape[1] else im, cv2.COLOR_GRAY2BGR)
        t_rel = cam_t[i] - cam_t[0]
        text(cam, f"T265 cam0 (fisheye)  {t_rel:6.1f} s / {cam_t[-1] - cam_t[0]:.0f} s", (14, 30), 0.65, box=True)

        m = bg.copy()
        polyline(m, gt_px[: i + 1], C_GT, 3)
        polyline(m, est_px[: i + 1], C_EST, 2)
        dot(m, gt_px[i], C_GT, 7)
        if np.isfinite(est_px[i, 0]):
            f = fwd_f[i, :2]
            if np.linalg.norm(f) > 1e-3:
                tip = est_px[i] + np.array([f[0], -f[1]]) / np.linalg.norm(f) * 28
                cv2.arrowedLine(m, tuple(np.round(est_px[i]).astype(int)), tuple(np.round(tip).astype(int)),
                                C_EST, 2, cv2.LINE_AA, tipLength=0.35)
            dot(m, est_px[i], C_EST, 6)
        err = np.linalg.norm(gt_f[i] - est_f[i])
        text(m, title, (16, 28), 0.7)
        text(m, f"GT (total station)", (16, 56), 0.55, C_GT)
        text(m, f"{a.label}  SE(3)-aligned, APE {ape:.2f} m" if not a.sim3 else f"{a.label}  Sim(3) s={s:.2f}, APE {ape:.2f} m",
             (190, 56), 0.55, C_EST)
        hud = f"v_GT {gt_v[i]:.2f} m/s" if np.isfinite(gt_v[i]) else "v_GT  -"
        hud += f"   |err| {err:.2f} m" if np.isfinite(err) else f"   {a.label}: initializing"
        text(m, hud, (H - 330, H - 16), 0.55)

        if np.isfinite(est_f[i, 0]) or np.isfinite(gt_f[i, 0]):
            c = est_f[i, :2] if np.isfinite(est_f[i, 0]) else gt_f[i, :2]
            j0 = np.searchsorted(cam_t, cam_t[i] - trail_s)
            r = radar(gt_f[j0: i + 1, :2], est_f[j0: i + 1, :2], c, fwd_f[i, :2])
            rs = r.shape[0]
            roi = cam[H - rs - 12: H - 12, cam_w - rs - 12: cam_w - 12]
            cv2.addWeighted(r, 0.85, roi, 0.15, 0, roi)

        vw.write(np.hstack([cam, m]))
        if n % 1000 == 0:
            print(f"  {n}/{len(frames)}", flush=True)
    vw.release()
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB, {len(frames)} frames @ {a.fps:g} fps)")


if __name__ == "__main__":
    main()
