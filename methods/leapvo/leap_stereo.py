"""LEAP-VO (Chen et al. CVPR 2024, upstream 7667cf3) with two priors in its patch bundle adjustment (variant 2 of 01.11):
  * stereo: every new patch gets the inverse depth from SGBM on the rectified pair as its initial value and as a prior
    (1/sigma^2 added to its Schur diagonal C, the pull to the prior to its gradient w) -> metric scale from the baseline;
  * gyro: between consecutive frames the camera relative rotation from the integrated gyro is a prior on the two poses,
    e = vee(skew(Rm^T R_j R_i^T)) (small-angle log), J_j = Rm^T, J_i = -E on the rotation block (lietorch SE3 tangent
    [tau, phi], left retraction Exp(dx) X), added to the pose Hessian B and gradient v before the Schur solve; the new
    pose is also initialised with the gyro rotation.
Upstream poses are T_cw (Gij = G_j G_i^-1). Input: a rectified stereo ASL dir (tools/rover/undistort_asl.py --stereo or
tools/m3ed/stereo_rect.py: mav0/{cam0,cam1,imu0}, intrinsics.yaml with T_imu_rect, baseline_m). Output: TUM of the IMU
(body) pose T_wb = T_wc T_cb, so evaluate.py / speed_eval.py treat it like the other VIO outputs.

Speed (--fp16, 02.11): the tracker network (forward + backward tracking, ~all of the 1.35 s/frame on a T4) runs under
fp16 autocast with fp32 outputs; BA stays fp32. Also: no torch.cuda.empty_cache() per frame, cudnn.benchmark, the next
frame's image read + SGBM in a CPU thread while the GPU works, the gyro prior accumulated with index_add_ instead of a
per-edge Python loop. run_stats.json gets per-stage GPU time (net / ba / other).

    python methods/leapvo/leap_stereo.py --leap <LEAP-VO repo> --weights leap_kernel.pth --asl <rect dir> --out <dir>
        [--mode mono|stereo|stereo_gyro] [--stride 2] [--t-max 60] [--fp16] [--gyro-sigma 2e-3]
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
import types

import cv2
import numpy as np
import torch
import yaml

VB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, VB)
from landmarks.flowcache import Gyro  # noqa: E402

Z_MIN = 0.3
SIGMA_DISP_PX = 0.5          # SGBM disparity noise -> inverse-depth sigma = SIGMA_DISP_PX / (f B)
GYRO_SIGMA_RAD = 2e-3        # default per consecutive-frame rotation (BMI055 / VN-100 noise x sqrt(dt) + bias drift, ~0.1 deg)


def shims():
    """torch_scatter.scatter_sum via index_add_ (no wheel for every torch); the visualiser deps are never used."""
    ts = types.ModuleType("torch_scatter")

    def scatter_sum(src, index, dim=-1, dim_size=None):
        dim = dim % src.dim()
        shape = list(src.shape); shape[dim] = dim_size if dim_size is not None else int(index.max()) + 1
        return torch.zeros(shape, dtype=src.dtype, device=src.device).index_add_(dim, index, src)
    ts.scatter_sum = scatter_sum
    sys.modules["torch_scatter"] = ts
    for name in ("moviepy", "moviepy.editor", "rerun"):
        m = types.ModuleType(name); m.ImageSequenceClip = None
        sys.modules.setdefault(name, m)


class NoVis:
    def __init__(self, *a, **k): pass
    def __getattr__(self, name): return lambda *a, **k: None


def quat2mat(q):  # (..., 4) xyzw -> (..., 3, 3)
    x, y, z, w = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def mat2quat(R):
    from scipy.spatial.transform import Rotation as Rot
    return torch.as_tensor(Rot.from_matrix(R.detach().cpu().numpy()).as_quat(), dtype=torch.float, device=R.device)


def make_ba(ba_mod, slam):
    """Upstream BA (main/backend/ba.py) with the stereo inverse-depth prior and the gyro rotation prior."""
    safe_scatter_add_mat, safe_scatter_add_vec = ba_mod.safe_scatter_add_mat, ba_mod.safe_scatter_add_vec
    block_matmul, block_solve, disp_retr, pose_retr = ba_mod.block_matmul, ba_mod.block_solve, ba_mod.disp_retr, ba_mod.pose_retr
    pops, kernel_w = ba_mod.pops, ba_mod.compute_kernel_weight

    def BA(poses, patches, intrinsics, targets, weights, lmbda, ii, jj, kk, bounds, ep=100.0, PRINT=False, fixedp=1,
           structure_only=False, loss="trivial"):
        b = 1
        n = max(ii.max().item(), jj.max().item()) + 1
        coords, v, (Ji, Jj, Jz) = pops.transform(poses, patches, intrinsics, ii, jj, kk, jacobian=True)
        p = coords.shape[3]
        r = targets - coords[..., p // 2, p // 2, :]
        v *= (r.norm(dim=-1) < 250).float()
        c = coords[..., p // 2, p // 2, :]
        v *= ((c[..., 0] > bounds[0]) & (c[..., 1] > bounds[1]) & (c[..., 0] < bounds[2]) & (c[..., 1] < bounds[3])).float()
        weights = weights * kernel_w(r, loss=loss)
        r = (v[..., None] * r).unsqueeze(dim=-1)
        weights = (v[..., None] * weights).unsqueeze(dim=-1)
        wJiT, wJjT, wJzT = ((weights * J).transpose(2, 3) for J in (Ji, Jj, Jz))
        Bii, Bij, Bji, Bjj = (torch.matmul(a, bb) for a, bb in ((wJiT, Ji), (wJiT, Jj), (wJjT, Ji), (wJjT, Jj)))
        Eik, Ejk = torch.matmul(wJiT, Jz), torch.matmul(wJjT, Jz)
        vi, vj = torch.matmul(wJiT, r), torch.matmul(wJjT, r)
        ii, jj = ii.clone() - fixedp, jj.clone() - fixedp
        n = n - fixedp
        kx, kk = torch.unique(kk, return_inverse=True, sorted=True)
        m = len(kx)
        B = (safe_scatter_add_mat(Bii, ii, ii, n, n) + safe_scatter_add_mat(Bij, ii, jj, n, n)
             + safe_scatter_add_mat(Bji, jj, ii, n, n) + safe_scatter_add_mat(Bjj, jj, jj, n, n)).view(b, n, n, 6, 6)
        E = (safe_scatter_add_mat(Eik, ii, kk, n, m) + safe_scatter_add_mat(Ejk, jj, kk, n, m)).view(b, n, m, 6, 1)
        C = safe_scatter_add_vec(torch.matmul(wJzT, Jz), kk, m)
        vv = (safe_scatter_add_vec(vi, ii, n) + safe_scatter_add_vec(vj, jj, n)).view(b, n, 1, 6, 1)
        w = safe_scatter_add_vec(torch.matmul(wJzT, r), kk, m)
        # --- stereo inverse-depth prior on the patches in this problem
        if slam.depth_prior:
            dw = slam.dprior_w_[kx]
            d = patches[0, kx, 2, p // 2, p // 2]
            C = C + dw.view(C.shape)
            w = w + (dw * (slam.dprior_[kx] - d)).view(w.shape)
        # --- gyro relative-rotation prior between consecutive frames i -> i+1 inside the window
        if slam.gyro_prior and n > 0:
            gi = torch.arange(max(fixedp - 1, 0), fixedp + n - 1, device=B.device)
            gi = gi[slam.rot_ok_[gi]]
            if len(gi):
                Rm = slam.rot_R_[gi]                                              # R_{c_j <- c_i}, j = i + 1
                Rw = quat2mat(poses.data[0, :, 3:7])
                Em = Rm.transpose(1, 2) @ Rw[gi + 1] @ Rw[gi].transpose(1, 2)
                e = 0.5 * torch.stack([Em[:, 2, 1] - Em[:, 1, 2], Em[:, 0, 2] - Em[:, 2, 0], Em[:, 1, 0] - Em[:, 0, 1]], -1)
                W = 1.0 / slam.gyro_sigma ** 2
                idx = (gi - fixedp, gi + 1 - fixedp)                              # i may be the fixed pose (-1)
                Js = (-Em, Rm.transpose(1, 2))
                g = torch.zeros(n + 1, 3, device=B.device)                        # row 0 = the fixed pose, dropped
                H = torch.zeros((n + 1) * (n + 1), 3, 3, device=B.device)
                for x, Jx in zip(idx, Js):
                    g.index_add_(0, x + 1, W * (Jx.transpose(1, 2) @ e[:, :, None])[..., 0])
                    for y, Jy in zip(idx, Js):
                        H.index_add_(0, (x + 1) * (n + 1) + y + 1, W * Jx.transpose(1, 2) @ Jy)
                vv[0, :, 0, 3:6, 0] -= g[1:]
                B[0, :, :, 3:6, 3:6] += H.view(n + 1, n + 1, 3, 3)[1:, 1:]
        if isinstance(lmbda, torch.Tensor):
            lmbda = lmbda.reshape(*C.shape)
        Q = 1.0 / (C + lmbda)
        EQ = E * Q[:, None]
        if structure_only or n == 0:
            dZ = (Q * w).view(b, -1, 1, 1)
        else:
            S = B - block_matmul(EQ, E.permute(0, 2, 1, 4, 3))
            y = vv - block_matmul(EQ, w.unsqueeze(dim=2))
            dX = block_solve(S, y, ep=ep, lm=1e-4)
            dZ = Q * (w - block_matmul(E.permute(0, 2, 1, 4, 3), dX).squeeze(dim=-1))
            dX = dX.view(b, -1, 6)
            dZ = dZ.view(b, -1, 1, 1)
        x, yy, disps = patches.unbind(dim=2)
        disps = disp_retr(disps, dZ, kx).clamp(min=1e-3, max=10.0)
        patches = torch.stack([x, yy, disps], dim=2)
        if not structure_only and n > 0:
            poses = pose_retr(poses, dX, fixedp + torch.arange(n))
        return poses, patches
    return BA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leap", required=True, help="LEAP-VO repo (built: pip install .)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--asl", required=True, help="rectified stereo ASL dir with intrinsics.yaml and mav0/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("mono", "stereo", "stereo_gyro"), default="stereo_gyro")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--t-max", type=float, default=None)
    ap.add_argument("--z-max", type=float, default=None, help="m, default f B / 2 px")
    ap.add_argument("--buffer", type=int, default=None)
    ap.add_argument("--fp16", action="store_true", help="tracker network under fp16 autocast (BA stays fp32)")
    ap.add_argument("--fp8", action="store_true", help="as --fp16 + the tracker's Linear layers in fp8 (torchao, sm_89+)")
    ap.add_argument("--patches", type=int, default=100,
                    help="points per frame, a perfect square (25, 49, 100, 196): one point per cell of a sqrt(M) x sqrt(M) grid. Upstream "
                         "grid_grad joins x and y with concat instead of stack, so more than one point per cell scrambles the coordinates")
    ap.add_argument("--select", choices=["upstream", "grad", "corner"], default="upstream",
                    help="point choice per grid cell among 8 random candidates: upstream grid_grad (scores the gradient at (x, x) "
                         "instead of (x, y): a bug, effectively random), grad (the same gradient score at the right place), corner "
                         "(Shi-Tomasi min eigenvalue of the 7x7 structure tensor: corners and blobs over edges and row texture)")
    ap.add_argument("--dump-tracks", action="store_true",
                    help="tracks.npz: per point stereo / final inverse depth, edges used / rejected, residual; full tracks of "
                         "the first keyframe (patches only on every kf_stride-th frame) at or after each raw multiple of --dump-every")
    ap.add_argument("--dump-every", type=int, default=48)
    ap.add_argument("--gyro-sigma", type=float, default=GYRO_SIGMA_RAD, help="rad, per consecutive-frame rotation prior")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    shims()
    sys.path.insert(0, a.leap); sys.path.insert(0, f"{a.leap}/main")
    from omegaconf import OmegaConf
    import main.leapvo as LV
    import main.backend.ba as ba_mod
    from main.backend.lietorch import SE3
    LV.LEAPVisualizer = NoVis
    torch.backends.cudnn.benchmark = True
    torch.cuda.empty_cache = lambda: None                    # upstream calls it every frame: a sync + allocator flush

    I = yaml.safe_load(open(f"{a.asl}/intrinsics.yaml"))
    fx, fy, cx, cy, Bm = I["fx"], I["fy"], I["cx"], I["cy"], I["baseline_m"]
    T_imu_rect = np.array(I["T_imu_rect"], float)
    T_rect_imu = np.linalg.inv(T_imu_rect)
    R_rB = T_rect_imu[:3, :3]
    zmax = a.z_max or fx * Bm / 2.0
    mav = f"{a.asl}/mav0"
    rows = [l.strip().split(",") for l in open(f"{mav}/cam0/data.csv") if l.strip() and l[0] != "#"]
    rows = rows[::a.stride]
    t = np.array([int(r[0]) for r in rows]) / 1e9
    if a.t_max:
        keep = t < t[0] + a.t_max; t = t[keep]; rows = [r for r, k in zip(rows, keep) if k]
    imu = np.loadtxt(f"{mav}/imu0/data.csv", delimiter=",", comments="#")
    gyro = Gyro(imu[:, 0] / 1e9, imu[:, 1:4], still_s=2.0)

    cfg = OmegaConf.load(f"{a.leap}/configs/demo.yaml")
    cfg.model.init_dir = a.weights
    grid = int(round(a.patches ** 0.5))
    assert grid * grid == a.patches, f"--patches {a.patches}: must be a perfect square (one point per grid cell)"
    cfg.slam.PATCHES_PER_FRAME, cfg.slam.PATCH_GEN = a.patches, f"grid_grad_{grid}"
    cfg.slam.BUFFER_SIZE = a.buffer or int(2 ** np.ceil(np.log2(len(t) + 64)))
    cfg.data.savedir, cfg.data.name = a.out, "run"
    cfg.save_video = cfg.save_plot = False
    H, Wd = I["height"], I["width"]
    ndisp = int(np.clip(np.ceil(fx * Bm / Z_MIN / 16) * 16, 64, 128))
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=ndisp, blockSize=5, P1=8 * 25, P2=32 * 25, uniquenessRatio=10,
                                 speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    slam = LV.LEAPVO(cfg, ht=H, wd=Wd)
    if a.select != "upstream":
        F = torch.nn.functional

        def score_map(image):
            gray = image.float().mean(0)[None, None]                                 # (1, 1, H, W)
            dx = F.pad(gray[..., :, 1:] - gray[..., :, :-1], (0, 1, 0, 0))
            dy = F.pad(gray[..., 1:, :] - gray[..., :-1, :], (0, 0, 0, 1))
            if a.select == "grad":
                return F.avg_pool2d((dx ** 2 + dy ** 2).sqrt(), 5, 1, 2)
            sxx, syy, sxy = (F.avg_pool2d(v, 7, 1, 3) for v in (dx * dx, dy * dy, dx * dy))
            return 0.5 * (sxx + syy) - ((0.5 * (sxx - syy)) ** 2 + sxy ** 2).sqrt()     # smaller eigenvalue

        def generate_patches(image):
            """upstream grid_grad (8 random candidates per cell, 15% cell margin), scored at the candidate itself"""
            gsz = int(round(M ** 0.5))
            per, ne, mg = M // (gsz * gsz), 8, 0.15
            Hc, Wc = H // gsz, Wd // gsz
            u = torch.rand(gsz * gsz, ne * per, 2, device="cuda") * (1 - 2 * mg) + mg
            oy, ox = torch.meshgrid(torch.arange(gsz, device="cuda"), torch.arange(gsz, device="cuda"), indexing="ij")
            x = (u[..., 0] * Wc + ox.reshape(-1, 1) * Wc).round()
            y = (u[..., 1] * Hc + oy.reshape(-1, 1) * Hc).round()
            sc = score_map(image)[0, 0][y.long().clamp(0, H - 1), x.long().clamp(0, Wd - 1)]
            top = sc.argsort(-1)[:, -per:]
            coords = torch.stack([x.gather(1, top), y.gather(1, top)], -1).view(1, -1, 2).float()
            grid_, _ = LV.coords_grid_with_index(torch.ones(1, 1, H, Wd, device="cuda"), device=slam.poses_.device)
            patches = LV.altcorr.patchify(grid_[0], coords, slam.P // 2).view(1, -1, 3, slam.P, slam.P)
            clr = LV.altcorr.patchify(image.unsqueeze(0).float(), coords + 0.5, 0).view(1, -1, 3)
            return patches, clr
        slam.generate_patches = generate_patches
    N, M = slam.N, slam.M
    slam.depth_prior = a.mode != "mono"
    slam.gyro_prior = a.mode == "stereo_gyro"
    slam.dprior_ = torch.zeros(N * M, device="cuda")
    slam.dprior_w_ = torch.zeros(N * M, device="cuda")
    slam.gyro_sigma = a.gyro_sigma
    slam.rot_R_ = torch.eye(3, device="cuda").repeat(N, 1, 1)
    slam.rot_ok_ = torch.zeros(N, dtype=torch.bool, device="cuda")
    tm = dict(net=0.0, ba=0.0)

    def timed(fn, key):
        def f(*args, **kw):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = fn(*args, **kw)
            torch.cuda.synchronize(); tm[key] += time.perf_counter() - t0
            return out
        return f

    def to32(x):
        if isinstance(x, torch.Tensor):
            return x.float() if x.is_floating_point() else x
        if isinstance(x, (list, tuple)):
            return type(x)(to32(y) for y in x)
        if isinstance(x, dict):
            return {k: to32(v) for k, v in x.items()}
        return x

    tm.update(fnet=0.0, former=0.0)                      # inside net: CNN image encoder / transformer updates
    slam.network.fnet.forward = timed(slam.network.fnet.forward, "fnet")
    slam.network.updateformer.forward = timed(slam.network.updateformer.forward, "former")
    n_fp8 = 0
    if a.fp8:
        # fp8 (e4m3) in the tracker's Linear layers only: one scale per weight tensor, activations scaled per tensor on the fly
        # (torchao, torch._scaled_mm on sm_89+). The CNN encoder and the rest of the net stay under fp16 autocast, BA fp32.
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerTensor, quantize_
        ok16 = lambda m, fqn: isinstance(m, torch.nn.Linear) and m.in_features % 16 == 0 and m.out_features % 16 == 0
        n_fp8 = sum(ok16(m, "") for m in slam.network.modules())
        n_lin = sum(isinstance(m, torch.nn.Linear) for m in slam.network.modules())
        slam.network.half()
        quantize_(slam.network, Float8DynamicActivationFloat8WeightConfig(granularity=PerTensor()), filter_fn=ok16)
        print(f"fp8: {n_fp8} of {n_lin} Linear layers quantized", flush=True)
    net_fwd = slam.network.forward
    if a.fp16 or a.fp8:
        def net16(*args, **kw):
            with torch.autocast("cuda", dtype=torch.float16):
                return to32(net_fwd(*args, **kw))
        slam.network.forward = timed(net16, "net")
    else:
        slam.network.forward = timed(net_fwd, "net")
    LV.BA = timed(make_ba(ba_mod, slam), "ba")
    w_d = (fx * Bm / SIGMA_DISP_PX) ** 2
    state = {}
    base_init_motion = slam.init_motion

    def init_motion():
        n = slam.n                                           # index of the frame just added
        if slam.depth_prior:
            xy = slam.patches_[n, :, :2, 0, 0].round().long()
            xs, ys = xy[:, 0].clamp(0, Wd - 1), xy[:, 1].clamp(0, H - 1)
            invd = state["invd"][ys, xs]
            ok = torch.isfinite(invd) & (invd > 1.0 / zmax) & (invd < 1.0 / Z_MIN)
            slam.patches_[n, ok, 2] = invd[ok].view(-1, 1, 1)
            slam.dprior_[n * M:(n + 1) * M] = torch.where(ok, invd, torch.zeros_like(invd))
            slam.dprior_w_[n * M:(n + 1) * M] = ok.float() * w_d
        base_init_motion()
        if n > 0 and state.get("Rrel") is not None:
            Rm = state["Rrel"]
            if slam.gyro_prior:
                slam.rot_R_[n - 1], slam.rot_ok_[n - 1] = Rm, True
                Rprev = quat2mat(slam.poses_[n - 1, 3:7])
                slam.poses_[n, 3:7] = mat2quat(Rm @ Rprev)

    slam.init_motion = init_motion
    if a.dump_tracks:
        acc = dict(n_edge=torch.zeros(N * M, device="cuda"), n_used=torch.zeros(N * M, device="cuda"),
                   res_sum=torch.zeros(N * M, device="cuda"), last_j=torch.full((N * M,), -1.0, device="cuda"))
        edges = []                                           # full tracks of the sampled frames
        base_remove = slam.remove_factors

        def harvest(m):
            if not m.any():
                return
            ii, jj, kk = slam.ii[m], slam.jj[m], slam.kk[m]
            with torch.no_grad():
                c = slam.reproject((ii, jj, kk))[..., slam.P // 2, slam.P // 2][0]              # (E, 2)
            tg, used = slam.targets[0, m], (slam.weights[0, m] > 0).any(-1)
            r = (c - tg).norm(dim=-1)
            acc["n_edge"].index_add_(0, kk, torch.ones_like(r))
            acc["n_used"].index_add_(0, kk, used.float())
            acc["res_sum"].index_add_(0, kk, torch.where(used, r, torch.zeros_like(r)))
            acc["last_j"].index_reduce_(0, kk, torch.where(used, jj.float(), torch.full_like(r, -1.0)), "amax")
            # patches live on every kf_stride-th frame (odd buffer indices with kf_stride 2): take the first such frame at or
            # after each raw multiple of --dump-every
            kf = int(cfg.slam.kf_stride)
            samp = ((ii * a.stride) % a.dump_every < kf * a.stride) & (ii % kf == 1)
            if samp.any():
                edges.append(torch.cat([kk[samp, None].float(), jj[samp, None].float(), tg[samp], c[samp], used[samp, None].float()],
                                       1).cpu())

        def remove_factors(m):
            harvest(m)
            base_remove(m)
        slam.remove_factors = remove_factors
    def load(k):
        """CPU part of frame k (image read + SGBM inverse depth), run one frame ahead in a thread."""
        L = cv2.imread(f"{mav}/cam0/data/{rows[k][1]}", cv2.IMREAD_GRAYSCALE)
        if not slam.depth_prior:
            return L, None
        Rr = cv2.imread(f"{mav}/cam1/data/{rows[k][1]}", cv2.IMREAD_GRAYSCALE)
        d = sgbm.compute(L, Rr).astype(np.float32) / 16.0
        d[d <= 0.5] = np.nan
        return L, d / (fx * Bm)

    pool = cf.ThreadPoolExecutor(1)
    nxt = pool.submit(load, 0)
    T0, n_ok = time.time(), 0
    for k in range(len(rows)):
        L, invd = nxt.result()
        if k + 1 < len(rows):
            nxt = pool.submit(load, k + 1)
        if invd is not None:
            state["invd"] = torch.as_tensor(invd, device="cuda")
        if k > 0:
            RB = gyro.rel(np.array([t[k - 1]]), np.array([t[k]]))[0]          # body k in body k-1
            Rc = R_rB @ RB @ R_rB.T                                            # camera k in camera k-1: R_{c(k-1) <- c(k)}
            state["Rrel"] = torch.as_tensor(Rc.T, dtype=torch.float, device="cuda")   # R_{c(k) <- c(k-1)} = R_j R_i^T
        img = torch.as_tensor(np.repeat(L[None], 3, 0), device="cuda")
        slam(float(t[k]), img, torch.as_tensor([fx, fy, cx, cy], dtype=torch.float, device="cuda"))
        n_ok += 1
        if k % 200 == 0:
            el = time.time() - T0
            print(f"frame {k}/{len(rows)}  {el:.0f} s  {el / (k + 1):.2f} s/frame  net {tm['net']:.0f} s  ba {tm['ba']:.0f} s",
                  flush=True)
    pool.shutdown()
    if a.dump_tracks:
        harvest(torch.ones_like(slam.kk, dtype=torch.bool))                     # edges still in the window at the end
        nM = slam.n * M
        pc = slam.patches_[:slam.n, :, :, slam.P // 2, slam.P // 2]              # (n, M, 3): u, v, inverse depth
        np.savez_compressed(f"{a.out}/tracks.npz", uv=pc[..., :2].cpu().numpy(), invd=pc[..., 2].cpu().numpy(),
                            invd_stereo=slam.dprior_[:nM].view(-1, M).cpu().numpy(),
                            stereo_ok=(slam.dprior_w_[:nM] > 0).view(-1, M).cpu().numpy(),
                            **{k: v[:nM].view(-1, M).cpu().numpy() for k, v in acc.items()},
                            edges=torch.cat(edges).numpy() if edges else np.zeros((0, 7), np.float32),
                            frame_file=np.array([r[1] for r in rows[:slam.n]]), raw_index=np.arange(slam.n) * a.stride,
                            t=np.asarray(t[:slam.n]), fx=fx, baseline=Bm, M=M, stride=a.stride)
    wall = time.time() - T0
    G = SE3(slam.poses_[:slam.n]).inv().matrix().cpu().numpy()                # T_wc
    T_wb = G @ T_rect_imu                                                      # T_wc T_cb
    from scipy.spatial.transform import Rotation as Rot
    q = Rot.from_matrix(T_wb[:, :3, :3]).as_quat()
    with open(f"{a.out}/traj_tum.txt", "w") as f:
        for i in range(slam.n):
            ts = slam.tlist[slam.tstamps_[i].item()]
            f.write(f"{ts:.9f} " + " ".join(f"{x:.6f}" for x in T_wb[i, :3, 3]) + " " + " ".join(f"{x:.7f}" for x in q[i]) + "\n")
    json.dump(dict(mode=a.mode, stride=a.stride, frames=n_ok, wall_s=wall, s_per_frame=wall / max(n_ok, 1), z_max=zmax,
                   baseline_m=Bm, fx=fx, sigma_disp_px=SIGMA_DISP_PX, gyro_sigma_rad=a.gyro_sigma, buffer=N, fp16=int(a.fp16), fp8=int(a.fp8), n_fp8_linear=n_fp8, patches=a.patches, select=a.select,
                   t_net_s=tm["net"], t_ba_s=tm["ba"], t_other_s=wall - tm["net"] - tm["ba"],
                   t_fnet_s=tm["fnet"], t_former_s=tm["former"], gpu=torch.cuda.get_device_name(0),
                   max_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                   gyro_bias=gyro.bias.tolist()), open(f"{a.out}/run_stats.json", "w"), indent=1)
    print(f"done: {n_ok} frames, {wall:.0f} s, {wall / max(n_ok, 1):.2f} s/frame -> {a.out}/traj_tum.txt", flush=True)


if __name__ == "__main__":
    main()
