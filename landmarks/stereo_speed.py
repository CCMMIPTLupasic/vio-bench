"""Two-frame stereo VO with the rotation from the gyro: speed from stereo depth + optical flow (ROVER T265, M3ED OVC).

Per frame pair (a, b = a + K): depth Z on the rectified left image (SGBM or FoundationStereo), DIS flow a -> b on the
rectified left image, then the camera translation is the only unknown: X_b = R^T X_a + t with R (orientation of the
camera at b in a) from the integrated gyro, solved per pixel by robust Gauss-Newton on the reprojection error (Huber).
No forward-motion assumption, no per-cell medians (both broke the cell version on ROVER turns, see report #speed).
The GT point moves differently from the camera during turns (ROVER: prism, M3ED: IMU), so the estimate is moved to it
with the lever arm.

One pass computes the flow once and solves t for every depth source x depth range (--depth, --z-max), so the variants
share the pairs and the flow exactly: <out>/<seq>__<depth>_z<zmax>.json (+ _pairs.npy).

    pixi run python -m landmarks.stereo_speed --seq garden_small_2024-05-29_1 --out results/fl/stereo_speed
    python -m landmarks.stereo_speed --rig m3ed --seq-dir <m3ed seq> --seq tree_tunnel --K 2 5 12 --depth sgbm fs \
        --fs-ckpt <FoundationStereo>/pretrained_models/23-51-11/model_best_bp2.pth --out <dir>
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import yaml

from landmarks.flowcache import FB_PX, Gyro, dis, fb_err, gt_disp

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "rover")
RECT = (640, 480)
RECT_HFOV = 110.0
Z_MIN = 0.3                # m
Z_MAX_ROVER = 8.0          # m, T265 baseline 6.35 cm: beyond ~8 m the SGBM disparity is < 2 px
D_MIN_PX = 2.0             # M3ED default range: Z_max = f B / D_MIN_PX
N_PTS = 3000
HUBER_PX = 1.0
MIN_PTS = 50


def load_rover(seq):
    c = yaml.safe_load(open(os.path.join(ROOT, "calib_t265.yaml")))
    cam = {}
    for k in ("cam0", "cam1"):
        fx, fy, cx, cy = c[k]["intrinsics"]
        cam[k] = (np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), np.array(c[k]["distortion"], float).reshape(4, 1),
                  np.array(c[k]["T_cam_imu"]))
    T10 = cam["cam1"][2] @ np.linalg.inv(cam["cam0"][2])             # p_cam1 = T10 p_cam0
    W, H = c["cam0"]["resolution"]
    R1, R2, P1, P2, Q = cv2.fisheye.stereoRectify(cam["cam0"][0], cam["cam0"][1], cam["cam1"][0], cam["cam1"][1], (W, H),
                                                  T10[:3, :3], T10[:3, 3], flags=cv2.CALIB_ZERO_DISPARITY,
                                                  newImageSize=RECT, balance=0.0, fov_scale=1.0)
    # stereoRectify's P for fisheye shrinks the focal length to fit the whole circle (fx ~25 px at 640x480):
    # use our own pinhole with ~110 deg HFOV, same for both cameras, rows aligned by R1/R2
    f = RECT[0] / 2 / np.tan(np.deg2rad(RECT_HFOV / 2))
    P1 = np.array([[f, 0, RECT[0] / 2, 0], [0, f, RECT[1] / 2, 0], [0, 0, 1, 0]])
    maps = [cv2.fisheye.initUndistortRectifyMap(cam[k][0], cam[k][1], R, P1[:3, :3], RECT, cv2.CV_32FC1)
            for k, R in (("cam0", R1), ("cam1", R2))]
    p_imu = np.r_[c["prism"]["position_in_imu"], 1.0]
    m = os.path.join(ROOT, seq, "asl", "mav0")
    return dict(maps=maps, K=P1[:3, :3], B=float(np.linalg.norm(T10[:3, 3])), size=RECT,
                R_rB=R1 @ cam["cam0"][2][:3, :3],                      # IMU -> rectified left
                ref=R1 @ (cam["cam0"][2] @ p_imu)[:3],                 # GT point (prism) in the rectified left frame
                mav=m, gt=os.path.join(ROOT, seq, "gt_tum.txt"), z_max=Z_MAX_ROVER)


def load_m3ed(seq_dir):
    """Converted M3ED sequence (tools/m3ed/m3ed_to_asl.py --right): OVC pair rectified as tools/m3ed/stereo_rect.py
    (common pinhole, half resolution); GT is the IMU/body pose, so the GT point is the IMU origin."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "m3ed"))
    import stereo_rect
    cal = yaml.safe_load(open(f"{seq_dir}/calib.yaml"))
    g = stereo_rect.rect_geometry(cal)
    K = np.array([[g["fx"], 0, g["cx"]], [0, g["fy"], g["cy"]], [0, 0, 1.0]])
    size = (g["width"], g["height"])
    maps = [stereo_rect.maps(cal[k], R, K, size) for k, R in (("cam0", g["R0"]), ("cam1", g["R1"]))]
    T_rect_imu = np.linalg.inv(g["T_imu_rect"])
    return dict(maps=maps, K=K, B=g["baseline"], size=size, R_rB=T_rect_imu[:3, :3], ref=T_rect_imu[:3, 3],
                mav=f"{seq_dir}/asl/mav0", gt=f"{seq_dir}/gt_tum.txt", z_max=g["fx"] * g["baseline"] / D_MIN_PX)


def read_asl(mav):
    rows = [l.strip().split(",") for l in open(f"{mav}/cam0/data.csv") if l.strip() and l[0] != "#"]
    t_ns = np.array([int(r[0]) for r in rows], np.int64)
    names = [r[1] if len(r) > 1 else f"{r[0]}.png" for r in rows]
    imu = np.loadtxt(f"{mav}/imu0/data.csv", delimiter=",", comments="#")
    return t_ns, names, imu


class FoundationStereo:
    """NVlabs FoundationStereo (ViT-L 23-51-11) on a rectified gray pair -> disparity (px), fp16 on CUDA."""

    def __init__(self, root, ckpt, iters):
        import types
        import torch
        from omegaconf import OmegaConf
        for mod in ("open3d", "trimesh"):              # imported by its Utils.py for point-cloud helpers only
            sys.modules.setdefault(mod, types.ModuleType(mod))
        sys.path.insert(0, root)
        from core.foundation_stereo import FoundationStereo as Net
        from core.utils.utils import InputPadder
        cfg = OmegaConf.load(f"{os.path.dirname(ckpt)}/cfg.yaml")
        cfg.setdefault("vit_size", "vitl")
        cfg["valid_iters"] = iters
        self.net = Net(OmegaConf.create(cfg))
        try:
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
        except Exception:                              # pickled extras in the checkpoint; the caller checked its sha256
            sd = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
        self.net.load_state_dict(sd)
        self.net.cuda().eval()
        self.torch, self.Padder, self.iters = torch, InputPadder, iters

    def __call__(self, l, r):
        torch = self.torch
        x = [torch.as_tensor(np.repeat(i[None], 3, 0)).cuda().float()[None] for i in (l, r)]
        pad = self.Padder(x[0].shape, divis_by=32, force_square=False)
        x = pad.pad(*x)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            d = self.net.forward(*x, iters=self.iters, test_mode=True)
        d = pad.unpad(d.float()).cpu().numpy().reshape(l.shape)
        d[np.arange(l.shape[1])[None, :] - d < 0] = np.nan           # matched outside the right image
        return d


def solve_t(Xa, ub, K, Rt, iters=8):
    """t with u_b ~ pi(K (Rt Xa + t)), robust GN (Huber). Returns t, inlier share, median residual px."""
    t = np.zeros(3)
    Y0 = Xa @ Rt.T
    for _ in range(iters):
        Y = Y0 + t
        z = Y[:, 2]
        u = np.stack([K[0, 0] * Y[:, 0] / z + K[0, 2], K[1, 1] * Y[:, 1] / z + K[1, 2]], 1)
        r = (u - ub).reshape(-1)
        J = np.zeros((len(Y), 2, 3))
        J[:, 0, 0] = K[0, 0] / z; J[:, 0, 2] = -K[0, 0] * Y[:, 0] / z ** 2
        J[:, 1, 1] = K[1, 1] / z; J[:, 1, 2] = -K[1, 1] * Y[:, 1] / z ** 2
        J = J.reshape(-1, 3)
        a = np.abs(r); w = np.where(a < HUBER_PX, 1.0, HUBER_PX / np.maximum(a, 1e-9))
        dt = np.linalg.lstsq(J * w[:, None] ** 0.5, -r * w ** 0.5, rcond=None)[0]
        t += dt
        if np.linalg.norm(dt) < 1e-5:
            break
    res = np.hypot(*(u - ub).T)
    return t, float((res < 2 * HUBER_PX).mean()), float(np.median(res))


def summarize(R, Ks, tg, pg):
    """R rows: t_a, t_b, K, |c|, |dp|, inliers, n, res, Zmed, Zp90 -> per-K pair and 1/3 s window errors vs GT."""
    out = {}
    for Kf in Ks:
        k = R[:, 2] == Kf
        ta, tb, dprism = R[k, 0], R[k, 1], R[k, 4]
        dt = tb - ta
        dgt = gt_disp(tg, pg, ta, tb)
        mv = (dgt / dt > 0.1) & np.isfinite(dprism)
        rel = np.abs(dprism[mv] - dgt[mv]) / dgt[mv]
        # 1 s and 3 s windows: mean of pair speeds vs GT net speed over the window
        win = {}
        for Wn in (1.0, 3.0):
            b = np.floor((ta - ta[0]) / Wn).astype(int)
            v = dprism / dt
            ve = np.array([np.nanmean(v[b == j]) if np.isfinite(v[b == j]).any() else np.nan for j in range(b.max() + 1)])
            t0 = ta[0] + np.arange(b.max() + 1) * Wn
            vg = gt_disp(tg, pg, t0, t0 + Wn) / Wn
            mm = (vg > 0.1) & np.isfinite(ve)
            rr = np.abs(ve[mm] - vg[mm]) / vg[mm]
            win[f"{Wn:g}s"] = dict(rel_med=float(np.median(rr)), rel_p90=float(np.percentile(rr, 90)),
                                   ratio_med=float(np.median(ve[mm] / vg[mm])), n=int(mm.sum()),
                                   coverage=float(mm.sum() / max((vg > 0.1).sum(), 1)))
        out[f"K{int(Kf)}"] = dict(dt_s=float(np.median(dt)), pair_rel_med=float(np.median(rel)),
                                  pair_ratio_med=float(np.median(dprism[mv] / dgt[mv])),
                                  coverage=float(mv.sum() / max((dgt / dt > 0.1).sum(), 1)),
                                  inlier_med=float(np.nanmedian(R[k, 5])), pts_med=float(np.median(R[k, 6])),
                                  res_px_med=float(np.nanmedian(R[k, 7])), zmed_m=float(np.nanmedian(R[k, 8])),
                                  zp90_m=float(np.nanmedian(R[k, 9])), **win)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rig", choices=("rover", "m3ed"), default="rover")
    ap.add_argument("--seq-dir", default=None, help="m3ed: converted sequence dir (calib.yaml, gt_tum.txt, asl/)")
    ap.add_argument("--K", type=int, nargs="+", default=[3, 6, 15], help="frame gaps")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--t-max", type=float, default=None)
    ap.add_argument("--depth", nargs="+", choices=("sgbm", "fs"), default=["sgbm"])
    ap.add_argument("--z-max", type=float, nargs="+", default=None, help="m, default: rig range (ROVER 8, M3ED f B / 2 px)")
    ap.add_argument("--gyro-still", type=float, default=None,
                    help="s of standstill at the start for the gyro bias; default 2, or 0 when the GT moves in them")
    ap.add_argument("--fs-root", default=None)
    ap.add_argument("--fs-ckpt", default=None)
    ap.add_argument("--fs-iters", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    C = load_rover(a.seq) if a.rig == "rover" else load_m3ed(a.seq_dir)
    t_ns, names, imu = read_asl(C["mav"])
    g = np.loadtxt(C["gt"])
    tg, pg = g[:, 0], g[:, 1:4]
    t = t_ns / 1e9
    if a.t_max:
        sel = t < t[0] + a.t_max; t, t_ns, names = t[sel], t_ns[sel], [n for n, s in zip(names, sel) if s]
    still = a.gyro_still
    if still is None:
        v0 = gt_disp(tg, pg, np.array([t[0]]), np.array([t[0] + 2.0]))[0] / 2.0
        still = 2.0 if v0 < 0.05 else 0.0
    gyro = Gyro(imu[:, 0] / 1e9, imu[:, 1:4], still_s=still)
    K, maps, R_rB, ref = C["K"], C["maps"], C["R_rB"], C["ref"]
    zmax = a.z_max or [C["z_max"]]
    print(f"{a.rig} {a.seq}: rectified {C['size']} fx {K[0, 0]:.1f}, baseline {C['B'] * 100:.2f} cm, frames {len(t)}, "
          f"{np.median(np.diff(t)) * 1e3:.1f} ms; gyro bias from {still:g} s {np.round(gyro.bias, 4)}; "
          f"depth {a.depth}, Z {Z_MIN}..{np.round(zmax, 1)} m", flush=True)
    ndisp = int(np.ceil(K[0, 0] * C["B"] / Z_MIN / 16) * 16)
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=int(np.clip(ndisp, 64, 128)), blockSize=5, P1=8 * 25, P2=32 * 25,
                                 uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    fs = FoundationStereo(a.fs_root, a.fs_ckpt, a.fs_iters) if "fs" in a.depth else None
    D = dis()
    cache = {}

    def rect(i, cam=0):
        if (i, cam) not in cache:
            l = cv2.imread(f"{C['mav']}/cam{cam}/data/{names[i]}", cv2.IMREAD_GRAYSCALE)
            cache[(i, cam)] = cv2.remap(l, *maps[cam], cv2.INTER_LINEAR)
            if len(cache) > 80:
                cache.pop(min(cache))
        return cache[(i, cam)]

    def depth(i, src):
        l, r = rect(i), rect(i, 1)
        if src == "sgbm":
            d = sgbm.compute(l, r).astype(np.float32) / 16
            d[d <= 0.5] = np.nan
        else:
            d = fs(l, r)
            d[d <= 0.05] = np.nan
        return K[0, 0] * C["B"] / d

    variants = [(s, z) for s in a.depth for z in zmax]
    vname = lambda s, z: f"{s}_z{z:g}"
    rng = np.random.default_rng(0)
    rows = {v: [] for v in variants}
    T0, Td = time.time(), {s: 0.0 for s in a.depth}
    starts = range(0, len(t) - max(a.K), a.step)
    for n_a, ia in enumerate(starts):
        Z = {}
        for s in a.depth:
            t1 = time.time(); Z[s] = depth(ia, s); Td[s] += time.time() - t1
        for Kf in a.K:
            ib = ia + Kf
            A, Bm = rect(ia), rect(ib)
            F = D.calc(A, Bm, None); Fb = D.calc(Bm, A, None)
            ok_f = fb_err(F, Fb) < FB_PX
            RB = gyro.rel(np.array([t[ia]]), np.array([t[ib]]))[0]     # body at b in body at a
            Rab = R_rB @ RB @ R_rB.T                                     # camera at b in camera at a
            for s, zm in variants:
                Za = Z[s]
                ok = ok_f & np.isfinite(Za) & (Za > Z_MIN) & (Za < zm)
                v, u = np.nonzero(ok)
                if len(u) < MIN_PTS:
                    rows[(s, zm)].append((t[ia], t[ib], Kf, np.nan, np.nan, np.nan, len(u), np.nan, np.nan, np.nan)); continue
                sel = rng.choice(len(u), min(N_PTS, len(u)), replace=False); u, v = u[sel], v[sel]
                z = Za[v, u]
                Xa = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
                ub = np.stack([u + F[v, u, 0], v + F[v, u, 1]], 1)
                tt, inl, res = solve_t(Xa, ub, K, Rab.T)
                c = -Rab @ tt                                            # camera b position in a
                dp = c + Rab @ ref - ref                                 # GT point displacement in a
                rows[(s, zm)].append((t[ia], t[ib], Kf, np.linalg.norm(c), np.linalg.norm(dp), inl, len(u), res,
                                      float(np.median(z)), float(np.percentile(z, 90))))
        if n_a % 50 == 0:                                                # keeps the Kaggle watchdog (20 min idle) quiet
            el = time.time() - T0
            print(f"  {ia}/{len(t)}  {el:.0f} s, eta {el / (n_a + 1) * (len(starts) - n_a - 1) / 60:.0f} min, "
                  f"depth s/frame {', '.join(f'{s} {Td[s] / (n_a + 1):.2f}' for s in a.depth)}", flush=True)
    for s, zm in variants:
        R = np.array(rows[(s, zm)], float)
        out = summarize(R, a.K, tg, pg)
        for k, o in out.items():
            print(f"{vname(s, zm):10s} {k:>3s} ({o['dt_s']:.2f}s): pair med {o['pair_rel_med']:.3f} ratio {o['pair_ratio_med']:.2f} | "
                  f"1s med {o['1s']['rel_med']:.3f} p90 {o['1s']['rel_p90']:.3f} ratio {o['1s']['ratio_med']:.2f} | "
                  f"3s med {o['3s']['rel_med']:.3f} ratio {o['3s']['ratio_med']:.2f} | pts {o['pts_med']:.0f} "
                  f"inl {o['inlier_med']:.2f} res {o['res_px_med']:.2f}px Z med {o['zmed_m']:.1f} p90 {o['zp90_m']:.1f} m",
                  flush=True)
        out.update(wall_s=time.time() - T0, depth_s_per_frame=Td[s] / max(len(starts), 1), rig=a.rig, depth=s, z_max=zm,
                   z_min=Z_MIN, step=a.step, gyro_still_s=still, baseline_m=C["B"], fx=float(K[0, 0]), frames=len(t))
        json.dump(out, open(f"{a.out}/{a.seq}__{vname(s, zm)}.json", "w"), indent=1)
        np.save(f"{a.out}/{a.seq}__{vname(s, zm)}_pairs.npy", R)


if __name__ == "__main__":
    main()
