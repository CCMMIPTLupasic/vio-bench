"""LEAP-VO (Chen et al. CVPR 2024, upstream 7667cf3) with two priors in its patch bundle adjustment (variant 2 of 01.11):
  * stereo: every new patch gets the inverse depth from SGBM on the rectified pair as its initial value and as a prior
    (1/sigma^2 added to its Schur diagonal C, the pull to the prior to its gradient w) -> metric scale from the baseline;
  * gyro: between consecutive frames the camera relative rotation from the integrated gyro is a prior on the two poses,
    e = vee(skew(Rm^T R_j R_i^T)) (small-angle log), J_j = Rm^T, J_i = -E on the rotation block (lietorch SE3 tangent
    [tau, phi], left retraction Exp(dx) X), added to the pose Hessian B and gradient v before the Schur solve; the new
    pose is also initialised with the gyro rotation.
The opt-in stereo_imu mode instead adds joint preintegrated IMU factors with
velocity, both biases and gravity; see IMU_INTEGRATION.md for its conditional
window approximation and required explicit noise/initialization configuration.
The rgbd/rgbd_gyro modes use a checked recorded optical-Z provider instead of
cam1/SGBM; rgbd needs no IMU or stereo baseline. See RGBD.md and --preflight-only.
Upstream poses are T_cw (Gij = G_j G_i^-1). Input: a rectified stereo ASL dir (tools/rover/undistort_asl.py --stereo or
tools/m3ed/stereo_rect.py: mav0/{cam0,cam1,imu0}, intrinsics.yaml with T_imu_rect, baseline_m). Output: TUM of the IMU
(body) pose T_wb = T_wc T_cb, so evaluate.py / speed_eval.py treat it like the other VIO outputs.

Speed (--fp16, 02.11): the tracker network (forward + backward tracking, ~all of the 1.35 s/frame on a T4) runs under
fp16 autocast with fp32 outputs; BA stays fp32. Also: no torch.cuda.empty_cache() per frame, cudnn.benchmark, the next
frame's image read + SGBM in a CPU thread while the GPU works, the gyro prior accumulated with index_add_ instead of a
per-edge Python loop. run_stats.json gets per-stage GPU time (net / ba / other).

    python methods/leapvo/leap_stereo.py --leap <LEAP-VO repo> --weights leap_kernel.pth --asl <rect dir> --out <dir>
        [--mode mono|stereo|stereo_gyro|stereo_imu] [--imu-config calibration.yaml] [--stride 2] [--t-max 60] [--fp16]
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import sys
import time
import types

import cv2
import numpy as np
import yaml

VB = '/home/andreyostanin/vb/gpu-handoff-20261210-r2/project'
sys.path.insert(0, VB)
from landmarks.flowcache import Gyro  # noqa: E402

Z_MIN = 0.3
SIGMA_DISP_PX = 0.5          # SGBM disparity noise -> inverse-depth sigma = SIGMA_DISP_PX / (f B)
GYRO_SIGMA_RAD = 2e-3        # default per consecutive-frame rotation (BMI055 / VN-100 noise x sqrt(dt) + bias drift, ~0.1 deg)


def processing_frame_count(times, stop_after_seconds=None):
    """Stop a cached prefix without changing the full-cache input identity."""
    if stop_after_seconds is None:
        return len(times)
    if not np.isfinite(stop_after_seconds) or stop_after_seconds<=0:
        raise ValueError('Processing stop must be positive finite seconds')
    return int(np.searchsorted(times,times[0]+stop_after_seconds,side='left'))


def shims(deterministic=False):
    """torch_scatter.scatter_sum via index_add_ (no wheel for every torch); the visualiser deps are never used."""
    ts = types.ModuleType("torch_scatter")

    def scatter_sum(src, index, dim=-1, dim_size=None):
        dim = dim % src.dim()
        shape = list(src.shape); shape[dim] = dim_size if dim_size is not None else int(index.max()) + 1
        previous = torch.are_deterministic_algorithms_enabled()
        if deterministic and not previous:
            torch.use_deterministic_algorithms(True)
        try:
            return torch.zeros(shape, dtype=src.dtype, device=src.device).index_add_(dim, index, src)
        finally:
            if deterministic and not previous:
                torch.use_deterministic_algorithms(False)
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


def joint_imu_active(slam,n):
    if getattr(slam,'joint_imu',None) is None:return False
    return slam.tlist[n-1]-slam.tlist[0]>=getattr(slam,'imu_start_seconds',0.)


def make_ba(ba_mod, slam):
    """Upstream BA (main/backend/ba.py) with the stereo inverse-depth prior and the gyro rotation prior."""
    safe_scatter_add_mat, safe_scatter_add_vec = ba_mod.safe_scatter_add_mat, ba_mod.safe_scatter_add_vec
    block_matmul, block_solve, disp_retr, pose_retr = ba_mod.block_matmul, ba_mod.block_solve, ba_mod.disp_retr, ba_mod.pose_retr
    pops, kernel_w = ba_mod.pops, ba_mod.compute_kernel_weight
    from native_joint_time import retained_camera_times

    def BA(poses, patches, intrinsics, targets, weights, lmbda, ii, jj, kk, bounds, ep=100.0, PRINT=False, fixedp=1,
           structure_only=False, loss="trivial"):
        audit = getattr(slam, "ba_auditor", None)
        revision = getattr(slam, 'joint_revision_model', None)
        if revision is not None:
            if structure_only: raise ValueError('Revision model requires a shared pose/depth solve')
            ii,jj,kk,targets,weights = revision.select(ii,jj,kk,targets,weights)
        input_weights = weights
        gyro_track_weights = None
        if getattr(slam, 'gyro_track_filter', None) is not None:
            gyro_track_weights = slam.gyro_track_filter.weights(kk, jj).to(weights.dtype)[None, :, None]
            weights = weights * gyro_track_weights
        b = 1
        n = max(ii.max().item(), jj.max().item()) + 1
        imu_active=joint_imu_active(slam,n)
        scale_schedule=getattr(slam,'scale_schedule',None)
        scale_packet=scale_schedule.at(float(slam.tlist[n-1]-slam.tlist[0])) if scale_schedule is not None else None
        scale_active=bool(scale_packet and scale_packet['apply'])
        scale_ell=getattr(slam,'adaptive_log_scale',0.)
        coords, v, (Ji, Jj, Jz) = pops.transform(poses, patches, intrinsics, ii, jj, kk, jacobian=True)
        p = coords.shape[3]
        r = targets - coords[..., p // 2, p // 2, :]
        v *= (r.norm(dim=-1) < 250).float()
        c = coords[..., p // 2, p // 2, :]
        v *= ((c[..., 0] > bounds[0]) & (c[..., 1] > bounds[1]) & (c[..., 0] < bounds[2]) & (c[..., 1] < bounds[3])).float()
        if revision is None:
            weights = weights * kernel_w(r, loss=loss)
        r = (v[..., None] * r).unsqueeze(dim=-1)
        weights = (v[..., None] * weights).unsqueeze(dim=-1)
        if getattr(slam,'graph_imu',None) is not None and not structure_only:
            return slam.graph_imu.update(poses,patches,intrinsics,targets,weights[...,0],ii,jj,kk,slam)
        if getattr(slam,"ba_selection", "none") != "none" and int(slam.counter)>=16 and n>fixedp:
            prediction=int(getattr(slam,"frontend_prediction_frame",slam.counter))
            if getattr(slam,"selection_prediction",None)!=prediction:
                from information_selector import point_schur_blocks,choose_tracks
                t_select=time.perf_counter();point_ids=torch.unique(kk,sorted=True)
                cpu=lambda x:x.detach().cpu().numpy() if isinstance(x,torch.Tensor) else np.asarray(x)
                blocks=point_schur_blocks(cpu(ii),cpu(jj),cpu(kk),cpu(point_ids),cpu(Ji[0]),cpu(Jj[0]),cpu(Jz[0]),
                    cpu(weights[0,...,0]),n,fixedp,cpu(slam.dprior_w_[point_ids]),cpu(lmbda))
                keep,selection=choose_tracks(blocks,cpu(point_ids),slam.M,slam.ba_points_per_frame,
                    mode=slam.ba_selection,seed=slam.selection_seed+prediction)
                slam.selection_keep=torch.as_tensor(keep,device=kk.device,dtype=kk.dtype)
                slam.selection_prediction=prediction
                slam.frontend_stats.setdefault("selection_updates",0);slam.frontend_stats["selection_updates"]+=1
                slam.frontend_stats.setdefault("selection_s",0.);slam.frontend_stats["selection_s"]+=time.perf_counter()-t_select
                slam.frontend_stats["last_selection"]=selection
                slam.frontend_stats.setdefault("selection_count_sum",0);slam.frontend_stats["selection_count_sum"]+=len(keep)
                with open(os.path.join(slam.selection_out,"selection.jsonl"),"a") as stream:
                    stream.write(json.dumps(dict(frame=int(slam.counter),prediction=prediction,point_ids=keep.tolist(),**selection))+"\n")
            weights=weights*torch.isin(kk,slam.selection_keep)[None,:,None,None]
        audit_payload = None
        if (audit is not None and not structure_only and n > fixedp
                and int(slam.counter) % audit.every == 0):
            point_ids = torch.unique(kk, sorted=True)
            audit_payload = dict(ii=ii, jj=jj, kk=kk, point_ids=point_ids,
                         poses_cw=poses.data[0, :n], intrinsics=intrinsics[0, :n],
                         timestamps=retained_camera_times(slam,n),
                         point_uvrho=patches[0, point_ids, :, p // 2, p // 2],
                         targets=targets[0], projection=c[0], base_weights=input_weights[0],
                         effective_weights=weights[0, ..., 0], residual=r[0, ..., 0],
                         Ji=Ji[0], Jj=Jj[0], Jz=Jz[0],
                         depth_prior_weight=slam.dprior_w_[point_ids] if slam.depth_prior else torch.zeros_like(point_ids, dtype=torch.float),
                         depth_prior=slam.dprior_[point_ids], lmbda=lmbda,
                         n_poses=n, fixedp=fixedp, ep=ep, lm=1e-4, gyro_prior=slam.gyro_prior,
                         joint_imu=imu_active)
            if scale_active:
                audit_payload.update(adaptive_scale=True, adaptive_log_scale=scale_ell,
                                     scale_prior_mean=scale_packet['fused_log_mean'],
                                     scale_prior_sigma=scale_packet['fused_log_sigma'])
        tracked_depth = getattr(slam, 'tracked_depth', None)
        if revision is not None:
            r,Ji,Jj,Jz,weights = revision.rows(poses,patches,intrinsics,r[...,0],Ji,Jj,Jz,v)
        elif tracked_depth is not None:
            # A depth sample is in target camera j, not in the source camera.
            # Add its pose/source-depth Jacobians before the common Schur solve.
            dr, dJi, dJj, dJz, dw = tracked_depth.rows(
                poses, patches, intrinsics, targets, weights, ii, jj, kk,
                frame=int(getattr(slam, 'frontend_prediction_frame', slam.counter)),
                birth_weights=slam.dprior_w_[kk] if slam.depth_prior else None)
            if gyro_track_weights is not None:
                # A mismatched target pixel also makes its sampled Z unreliable.
                dw = dw * gyro_track_weights.unsqueeze(-1)
            r = torch.cat([r, dr], dim=2)
            weights = torch.cat([weights, dw], dim=2)
            Ji = torch.cat([Ji, dJi], dim=2)
            Jj = torch.cat([Jj, dJj], dim=2)
            Jz = torch.cat([Jz, dJz], dim=2)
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
            if revision is not None:
                dw = revision.birth(kx,d,slam.dprior_[kx],dw)
            if scale_active:
                scale_raw_weight=dw
                scale_raw_prior=slam.dprior_[kx]
                dw=dw*math.exp(2*scale_ell)
                target_prior=scale_raw_prior*math.exp(-scale_ell)
            if getattr(slam,'depth_prior_policy','baseline')=='robust1':
                error_px=(slam.dprior_[kx]-d)*slam.stereo_fB
                dw=dw*torch.clamp(1./error_px.abs().clamp_min(1e-6),max=1.)
                if audit_payload is not None:audit_payload['depth_prior_weight']=dw
            C = C + dw.view(C.shape)
            w = w + (dw * ((target_prior if scale_active else slam.dprior_[kx]) - d)).view(w.shape)
        if getattr(slam,'rotation_imu',None) is not None and n>0:
            slam.rotation_imu.add(B,vv,poses,fixedp,n)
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
        def rebuild_scale_snapshot():
            cpu=lambda value:value.detach().cpu().numpy() if isinstance(value,torch.Tensor) else np.asarray(value)
            return dict(ii=cpu(ii+fixedp),jj=cpu(jj+fixedp),kk=cpu(kx[kk]),point_ids=cpu(kx),
                Ji=cpu(Ji[0]),Jj=cpu(Jj[0]),Jz=cpu(Jz[0]),effective_weights=cpu(weights[0,...,0]),
                residual=cpu(r[0,...,0]),point_uvrho=np.column_stack([np.zeros((m,2)),cpu(d)]),
                depth_prior=cpu(scale_raw_prior),depth_prior_weight=cpu(scale_raw_weight),
                n_poses=n+fixedp,fixedp=fixedp,ep=ep,lm=1e-4,lmbda=cpu(lmbda),frame=int(slam.counter),
                adaptive_log_scale=scale_ell,scale_prior_mean=scale_packet['fused_log_mean'],
                scale_prior_sigma=scale_packet['fused_log_sigma'])
        if structure_only or n == 0:
            if scale_active:
                from soft_scale import torch_scale_step
                empty=torch.zeros((1,0,0,6,6),device=Q.device,dtype=Q.dtype)
                _,dZ,new_ell=torch_scale_step(empty,torch.zeros((1,0,1,6,1),device=Q.device,dtype=Q.dtype),
                    torch.zeros((1,0,m,6,1),device=Q.device,dtype=Q.dtype),Q,w,d,scale_raw_prior,scale_raw_weight,
                    scale_ell,scale_packet['fused_log_mean'],scale_packet['fused_log_sigma'],ep)
                slam.adaptive_log_scale=new_ell
                dZ=dZ.view(b,-1,1,1)
            else:
                dZ = (Q * w).view(b, -1, 1, 1)
        else:
            S = B - block_matmul(EQ, E.permute(0, 2, 1, 4, 3))
            y = vv - block_matmul(EQ, w.unsqueeze(dim=2))
            if revision is not None:
                revision.bind_objective(poses,patches,intrinsics,fixedp,E,Q,w,bounds=bounds,
                    project=lambda *a:pops.transform(*a,jacobian=False,valid=True),pose_retract=pose_retr,
                    depth_retract=disp_retr,block_matmul=block_matmul)
                slam.gyro_bias_ba.visual_energy = revision.energy
            if scale_active:
                from soft_scale import torch_scale_step
                dX,dZ,new_ell=torch_scale_step(S,y,E,Q,w,d,scale_raw_prior,scale_raw_weight,
                    scale_ell,scale_packet['fused_log_mean'],scale_packet['fused_log_sigma'],ep,
                    rebuild_snapshot=rebuild_scale_snapshot)
                slam.adaptive_log_scale=new_ell
                with open(os.path.join(slam.scale_out,'adaptive_scale_iterations.jsonl'),'a') as stream:
                    stream.write(json.dumps(dict(frame=int(slam.counter),**scale_packet,
                        log_scale_before=scale_ell,log_scale_after=new_ell))+"\n")
            elif imu_active:
                from joint_imu import torch_joint_step
                dX = torch_joint_step(slam.joint_imu, poses, slam.tlist, fixedp, S, y, ep)
            elif getattr(slam,'gyro_bias_ba',None) is not None and slam.gyro_bias_ba.active(float(retained_camera_times(slam,n+fixedp)[-1])):
                from joint_imu import torch_joint_step
                dX = torch_joint_step(slam.gyro_bias_ba,poses,retained_camera_times(slam,n+fixedp),fixedp,S,y,ep)
                if revision is not None:
                    backend=slam.gyro_bias_ba
                    revision.record(backend.accepted_alpha,backend.visual_cost_before,backend.visual_cost_after,gyro=True)
            else:
                dX = block_solve(S, y, ep=ep, lm=1e-4)
                if revision is not None: dX = revision.visual_step(dX)
            if not scale_active:
                alpha = revision.step_alpha if revision is not None else 1.
                dZ = Q * (alpha*w - block_matmul(E.permute(0, 2, 1, 4, 3), dX).squeeze(dim=-1))
            dX = dX.view(b, -1, 6)
            dZ = dZ.view(b, -1, 1, 1)
        if audit_payload is not None:
            audit_payload['schema']=np.asarray('tracked-depth3-native-Schur-v1' if getattr(slam,'tracked_depth',None) is not None else 'visual2-native-Schur-v1')
            audit_payload.update(residual_augmented=r[0,...,0],
                effective_weights_augmented=weights[0,...,0],
                Ji_augmented=Ji[0],Jj_augmented=Jj[0],Jz_augmented=Jz[0],
                schur_S=S[0],schur_y=y[0],depth_E=E[0],depth_Q=Q[0],depth_w=w[0],
                joint_gyro=bool(getattr(slam,'gyro_bias_ba',None) is not None
                    and slam.gyro_bias_ba.active(float(retained_camera_times(slam,n+fixedp)[-1]))))
            audit.record(int(slam.counter), **audit_payload,
                         delta_pose_gpu=dX[0], delta_depth_gpu=dZ.reshape(-1))
        x, yy, disps = patches.unbind(dim=2)
        disps = disp_retr(disps, dZ, kx).clamp(min=1e-3, max=10.0)
        patches = torch.stack([x, yy, disps], dim=2)
        if not structure_only and n > 0:
            poses = pose_retr(poses, dX, fixedp + torch.arange(n))
        return poses, patches
    return BA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leap", help="LEAP-VO repo; required for inference, unused by CPU preflight")
    ap.add_argument("--weights", help="Required for inference, unused by CPU preflight")
    ap.add_argument("--asl", required=True, help="prepared pinhole ASL dir with intrinsics.yaml and mav0/")
    ap.add_argument("--out", help="Run output directory; optional JSON receipt directory for CPU preflight")
    ap.add_argument("--mode", choices=("mono", "stereo", "stereo_gyro", "stereo_imu", "rgbd", "rgbd_gyro"), default="stereo_gyro")
    ap.add_argument('--depth-source', choices=('sgbm', 'registered'), default='sgbm',
                    help='Opt-in recorded metric depth aligned to cam0; default retains stereo SGBM')
    ap.add_argument('--output-frame', choices=('imu', 'camera'), help='Default: camera for RGB-D, imu for legacy modes')
    ap.add_argument('--image-channels', choices=('gray', 'rgb'), default='gray',
                    help='gray repeats one channel for the tracker; rgb preserves color and SP converts RGB to gray')
    ap.add_argument('--depth-sigma-abs-m', type=float, default=.03)
    ap.add_argument('--depth-sigma-rel', type=float, default=.02)
    ap.add_argument('--depth-noise-model', choices=('linear', 'disparity'), default='linear',
                    help='disparity: constant sigma in px for manifest-declared SGBM maps; linear retains RGB-D defaults')
    ap.add_argument('--depth-sigma-disp-px', type=float, default=.5)
    ap.add_argument('--depth-max-dt-ms', type=float, default=20.)
    ap.add_argument('--depth-missing-policy', choices=('visual', 'error'), default='visual')
    ap.add_argument('--depth-edge-relative', type=float, default=.1)
    ap.add_argument('--depth-max-precision', type=float, default=1e6)
    ap.add_argument('--rgbd-depth-observations', choices=('birth', 'tracked'), default='birth',
                    help='tracked: add registered target-depth factors along accepted tracks; birth retains legacy priors')
    ap.add_argument('--track-depth-cache-frames', type=int, default=32,
                    help='Bound on CPU depth maps retained by tracked-depth observations')
    ap.add_argument('--track-depth-huber-sigma', type=float, default=3.,
                    help='Robust threshold in assumed depth-noise standard deviations')
    ap.add_argument('--dump-track-depth', action='store_true',
                    help='Save per-prediction depth observation snapshots; latest snapshot is always saved in tracked mode')
    ap.add_argument('--rgbd-gyro-max-gap-ms', type=float, default=20.)
    ap.add_argument('--track-gyro-config', help='Opt-in explicit JSON calibration for gyro+source-Z track weights; rgbd/common CT3 only')
    ap.add_argument('--track-gyro-imu-csv',help='Explicit raw IMU CSV sidecar; visual/depth inputs stay unchanged')
    ap.add_argument('--rotation-imu-config',help='Exact gyro SO3 BA factor sidecar, no pose seeding')
    ap.add_argument('--track-image-refine',action='store_true',help='Opt-in image-confirmed LK remeasurement with gyro or accepted VI-state projection; raw CT3 stays unchanged')
    ap.add_argument('--graph-imu-config',help='Joint fixed-lag raw visual/depth/IMU factor graph sidecar')
    ap.add_argument('--graph-gyro-config',help='Joint raw visual/depth/native AHRS graph with estimated gyro bias; accelerometer off')
    ap.add_argument('--gyro-bias-ba-config',help='Native AHRS + joint window bias in the original visual/depth Schur solve; no accelerometer')
    ap.add_argument('--emit-packet-poses',action='store_true',help='Append-only current native visual pose at each completed CT3 packet, for paired controls')
    ap.add_argument('--dump-track-gyro', action='store_true', help='Save derived weights once per CT3 prediction; raw track cache remains unchanged')
    ap.add_argument('--preflight-only', action='store_true', help='Validate all selected RGB-D inputs on CPU; imports no torch or model')
    ap.add_argument("--imu-config", help="Explicit calibrated noise, timing and initialization YAML; required for stereo_imu")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--t-max", type=float, default=None)
    ap.add_argument("--max-frames", type=int, default=None, help="technical smoke prefix; not a quality result")
    ap.add_argument("--z-max", type=float, default=None, help="m, default f B / 2 px")
    ap.add_argument("--buffer", type=int, default=None)
    ap.add_argument('--cuda-memory-limit-mib',type=int,help='Optional allocator cap; cached tracking only')
    ap.add_argument('--stereo-depth-scale',type=float,default=1.,help='Separate fixed depth-calibration control: z=s*z_stereo, not a GT scale fit')
    ap.add_argument('--stereo-ray-calibration',help='GT-free explicit stereo geometry in unchanged left/right image coordinates; cached stereo diagnostic only')
    ap.add_argument('--stereo-ray-mode',choices=('corrected','weights_gate_control'),default='corrected',help='Same calibrated precision/common validity; control retains raw depth means')
    ap.add_argument('--adaptive-scale-schedule',help='Opt-in frozen-reference 15s uncertainty schedule; shared latent scale, cached stereo replay only')
    ap.add_argument('--stop-after-seconds',type=float,help='Technical cached-prefix smoke; preserve the full input/cache identity')
    ap.add_argument('--imu-start-seconds',type=float,default=0.,help='Separate initializer control: delay joint IMU factors by this many physical seconds')
    ap.add_argument("--fp16", action="store_true", help="tracker network under fp16 autocast (BA stays fp32)")
    ap.add_argument("--fp8", action="store_true", help="as --fp16 + the tracker's Linear layers in fp8 (torchao, sm_89+)")
    ap.add_argument("--patches", type=int, default=100,
                    help="points per frame, a perfect square (25, 49, 100, 196): one point per cell of a sqrt(M) x sqrt(M) grid. Upstream "
                         "grid_grad joins x and y with concat instead of stack, so more than one point per cell scrambles the coordinates")
    ap.add_argument("--select", choices=["upstream", "grad", "corner", "superpoint", "cached"], default="upstream",
                    help="point choice per grid cell among 8 random candidates: upstream grid_grad (scores the gradient at (x, x) "
                         "instead of (x, y): a bug, effectively random), grad (the same gradient score at the right place), corner "
                         "(Shi-Tomasi min eigenvalue of the 7x7 structure tensor: corners and blobs over edges and row texture)")
    ap.add_argument("--dump-tracks", action="store_true",
                    help="tracks.npz: per point stereo / final inverse depth, edges used / rejected, residual; full tracks of "
                         "the first keyframe (patches only on every kf_stride-th frame) at or after each raw multiple of --dump-every")
    ap.add_argument("--dump-every", type=int, default=48)
    ap.add_argument("--dump-ba-every", type=int, default=0,
                    help="diagnostic only: save last visual/depth BA linearization every N processed frames; 0 disables; adds sync/I/O")
    ap.add_argument("--dump-augmented-visual",action="store_true",help="selected tracked-depth3 and exact visual Schur diagnostics; incompatible with legacy 2-row replay")
    ap.add_argument("--seed", type=int, default=None, help="explicit RNG seed; unset preserves historical behavior")
    ap.add_argument("--deterministic-ba", action="store_true", help="deterministic scatter reductions and cuBLAS workspace for cache parity")
    ap.add_argument('--ba-iters',type=int,default=None,help='optional optimizer-convergence control; default keeps upstream iteration count')
    ap.add_argument("--depth-prior-policy",choices=("baseline","lr1","random_lr1","min_disp4","robust1"),default="baseline",
                    help="cached-track diagnosis: gate only stereo prior weights; preserve visual factors and initial depths")
    ap.add_argument("--cpu-threads", type=int, default=None)
    ap.add_argument("--tracker", choices=["leap", "cotracker3", "cached"], default="leap")
    ap.add_argument("--track-filter", choices=["native", "common"], default="native",
                    help="common: visibility/boundary/track length + robust BA/map filtering, no LEAP-only static/covariance gates")
    ap.add_argument("--cotracker", help="pinned official co-tracker checkout")
    ap.add_argument("--cotracker-weights")
    ap.add_argument("--superpoint", help="pinned official SuperPoint checkout")
    ap.add_argument("--superpoint-weights")
    ap.add_argument("--points-in", help="source-query cache for exact matched-query comparisons")
    ap.add_argument("--cache-in", help="CoTracker measurements for BA-only replay")
    ap.add_argument('--cache-noise-ablation',action='store_true',
                    help='Explicit linear->disparity replay of identical raw measurements; all other cache fields strict')
    ap.add_argument("--save-front-cache", action="store_true", help="cache source points and CoTracker measurements, no GT")
    ap.add_argument("--initial-depth-seed", type=int, default=None,
                    help="matched-frontend experiment: deterministic per-frame bootstrap depths, independent of model/query RNG; unset preserves legacy")
    ap.add_argument("--ba-selection", choices=["none","random","information"], default="none")
    ap.add_argument("--ba-points-per-frame", type=int, default=50)
    ap.add_argument("--gyro-sigma", type=float, default=GYRO_SIGMA_RAD, help="rad, per consecutive-frame rotation prior")
    ap.add_argument('--record-track-confidence',action='store_true',help='Expose/cache raw CoTracker3 confidence; no visual-weight change')
    ap.add_argument('--track-depth-confidence-min',type=float,default=None,help='Opt-in target-depth gate; score is not calibrated geometric precision')
    ap.add_argument('--track-depth-confidence-scope',choices=('missing-birth','all'),default='missing-birth')
    ap.add_argument('--track-depth-confidence-mode',choices=('threshold','soft'),default='threshold',help='Soft multiplies final robust depth precision by confidence**power')
    ap.add_argument('--track-depth-confidence-power',type=float,default=1.)
    ap.add_argument('--joint-measurement-config',help='Opt-in latest-revision correlated Student-t pixel/depth model')
    a = ap.parse_args()
    if a.joint_measurement_config:
        if (not a.gyro_bias_ba_config or a.mode!='rgbd' or a.track_filter!='common'
                or a.tracker not in ('cached','cotracker3') or a.rgbd_depth_observations!='tracked'
                or a.ba_selection!='none' or a.depth_prior_policy!='baseline' or a.adaptive_scale_schedule
                or a.track_depth_confidence_min is not None or a.track_image_refine or a.dump_ba_every):
            ap.error('Revision model requires native gyro-bias RGB-D/common tracked depth; no extra selection/confidence/refinement or legacy audit')
    if a.mode in ('rgbd', 'rgbd_gyro'):
        a.depth_source = 'registered'
    from confidence_depth import validate_options
    validate_options(a)
    if a.depth_source == 'registered':
        # Keep the early --mode stereo --depth-source registered spelling usable.
        a.mode = {'stereo': 'rgbd', 'stereo_gyro': 'rgbd_gyro'}.get(a.mode, a.mode)
        if (a.mode not in ('rgbd', 'rgbd_gyro') or a.depth_prior_policy != 'baseline' or
                a.stereo_depth_scale != 1. or a.stereo_ray_calibration or a.adaptive_scale_schedule):
            ap.error('Registered depth requires raw metric priors; no stereo-specific calibration/gating or joint IMU')
        if a.z_max is None:
            ap.error('RGB-D requires explicit --z-max in metres, independent of stereo baseline')
    if a.rgbd_depth_observations == 'tracked':
        if a.depth_source != 'registered':
            ap.error('Tracked depth observations require registered RGB-D inputs')
        if (a.track_depth_cache_frames < 1 or not np.isfinite(a.track_depth_huber_sigma)
                or a.track_depth_huber_sigma <= 0):
            ap.error('Tracked depth requires positive cache size and robust threshold')
        if a.dump_ba_every and not a.dump_augmented_visual:
            ap.error('Legacy BA audit/replay does not model tracked-depth factors; use --dump-track-depth')
    elif a.dump_track_depth:
        ap.error('--dump-track-depth requires --rgbd-depth-observations tracked')
    if a.track_gyro_config:
        if (a.mode != 'rgbd' or a.track_filter != 'common' or a.tracker not in ('cotracker3','cached')
                or a.rgbd_depth_observations != 'tracked' or a.dump_ba_every):
            ap.error('Track gyro requires mode rgbd, tracked depth, common CT3/cached tracks and no legacy BA dump')
    elif a.dump_track_gyro:
        ap.error('--dump-track-gyro requires --track-gyro-config')
    if sum(bool(x) for x in [a.track_gyro_config,a.rotation_imu_config,a.graph_imu_config,a.graph_gyro_config,a.gyro_bias_ba_config])>1:
        ap.error('IMU variants must be evaluated separately')
    if (a.rotation_imu_config or a.graph_imu_config) and (a.mode!='rgbd' or a.tracker!='cached' or a.track_filter!='common'):
        ap.error('New IMU BA variants require cached RGB-D/common observations')
    if a.graph_gyro_config and (a.mode!='rgbd' or a.tracker not in ('cached','cotracker3') or a.track_filter!='common'):
        ap.error('Joint gyro graph requires RGB-D, common CT3/cached observations')
    if a.graph_gyro_config and a.rgbd_depth_observations!='tracked':
        ap.error('--graph-gyro-config requires --rgbd-depth-observations tracked')
    if a.gyro_bias_ba_config and (a.mode!='rgbd' or a.tracker not in ('cached','cotracker3') or a.track_filter!='common' or a.rgbd_depth_observations!='tracked' or a.adaptive_scale_schedule):
        ap.error('Gyro-bias BA requires RGB-D/common CT3 or cached, tracked depth and no adaptive scale')
    if a.track_image_refine and not (a.rotation_imu_config or a.graph_imu_config or a.graph_gyro_config):
        ap.error('--track-image-refine requires an explicit rotation or joint graph config')
    a.output_frame = a.output_frame or ('camera' if a.depth_source == 'registered' else 'imu')
    rgbd = None
    rgbd_preflight = None
    track_gyro = track_gyro_geometry = track_gyro_payload = None
    if a.depth_noise_model == 'disparity' and a.depth_source != 'registered':
        ap.error('--depth-noise-model disparity requires registered SGBM maps; legacy stereo already uses disparity noise')
    if a.cache_noise_ablation and (a.tracker!='cached' or a.depth_source!='registered' or a.depth_noise_model!='disparity'):
        ap.error('--cache-noise-ablation requires cached registered-depth disparity replay')
    if a.depth_source == 'registered':
        from rgbd_inputs import RGBDSequence, selected_rows
        rgbd = RGBDSequence(a.asl, z_min=Z_MIN, z_max=a.z_max,
            sigma_abs_m=a.depth_sigma_abs_m, sigma_rel=a.depth_sigma_rel,
            max_dt_ms=a.depth_max_dt_ms, missing_policy=a.depth_missing_policy,
            edge_relative=a.depth_edge_relative, max_precision=a.depth_max_precision,
            noise_model=a.depth_noise_model, sigma_disp_px=a.depth_sigma_disp_px)
        rgbd_rows = selected_rows(rgbd.rows, a.stride, a.t_max, a.max_frames)
        rgbd.validate_pose_frame(a.output_frame, use_gyro=a.mode == 'rgbd_gyro', rows=rgbd_rows,
                                 max_imu_gap_ms=a.rgbd_gyro_max_gap_ms)
        rgbd_preflight = rgbd.validate_all(rgbd_rows)
        rgbd_preflight.update(mode=a.mode, image_channels=a.image_channels, output_frame=a.output_frame,
                              imu_used=a.mode == 'rgbd_gyro',
                              gyro_max_gap_ms=a.rgbd_gyro_max_gap_ms if a.mode == 'rgbd_gyro' else None,
                              sensor_usage=rgbd.sensor_usage(a.image_channels, a.mode == 'rgbd_gyro',
                                                            tracker=a.tracker, detector=a.select))
        rgbd_preflight['depth_observations'] = a.rgbd_depth_observations
        if a.track_gyro_config:
            from gyro_tracks import read_config
            track_gyro,track_gyro_geometry,track_gyro_payload = read_config(
                a.track_gyro_config,a.track_gyro_imu_csv or os.path.join(a.asl,'mav0/imu0/data.csv'))
            gyro_coverage = track_gyro.coverage(np.array([r[0] for r in rgbd_rows])/1e9)
            if not gyro_coverage['available']:
                ap.error('Track gyro has no usable camera intervals; check timing and IMU coverage')
            rgbd_preflight['track_gyro'] = dict(config=track_gyro_payload,coverage=gyro_coverage)
            rgbd_preflight['imu_used'] = True
            rgbd_preflight['sensor_usage']['imu'] = dict(model=rgbd_preflight['sensor_usage']['imu']['model'],recorded=True,used=True,
                signals='gyro rad/s only -> geometric track weights',accelerometer_used=False,
                calibration='explicit track-gyro JSON, separate from frozen visual input/cache identity')
        if a.rotation_imu_config or a.graph_imu_config or a.graph_gyro_config or a.gyro_bias_ba_config:
            from imu_rotation import load_sidecar
            sidecar,raw_imu,camera_gyro=load_sidecar(a.rotation_imu_config or a.graph_imu_config or a.graph_gyro_config or a.gyro_bias_ba_config)
            coverage=camera_gyro.coverage(np.array([r[0] for r in rgbd_rows])/1e9)
            if not coverage['available']:ap.error('No usable calibrated IMU intervals')
            gyro_mode=sidecar.get('gyro_mode','estimate') if (a.graph_gyro_config or a.gyro_bias_ba_config) else None
            if (a.graph_gyro_config or a.gyro_bias_ba_config) and gyro_mode not in ('visual','fixed','estimate'):
                ap.error('gyro_mode must be visual, fixed or estimate')
            rgbd_preflight['imu_used']=gyro_mode!='visual'
            rgbd_preflight['imu_sidecar']=dict(config=sidecar,coverage=coverage)
            imu_use=('joint graph gyro+acc' if a.graph_imu_config else 'gyro-bias in original visual Schur' if a.gyro_bias_ba_config else 'joint raw visual/gyro graph with bias state' if a.graph_gyro_config else 'gyro relative-rotation BA factors')
            rgbd_preflight['sensor_usage']['imu']=dict(used=imu_use if gyro_mode!='visual' else False,accelerometer_used=bool(a.graph_imu_config),gyro_bias_estimated=bool(a.graph_imu_config or ((a.graph_gyro_config or a.gyro_bias_ba_config) and gyro_mode=='estimate')))
        a.rgbd_identity = dict(rgbd.identity, image_channels=a.image_channels)
        if a.preflight_only:
            if a.out:
                os.makedirs(a.out, exist_ok=True)
                with open(os.path.join(a.out, 'rgbd_preflight.json'), 'w') as stream:
                    json.dump(rgbd_preflight, stream, ensure_ascii=False, indent=2)
            print(json.dumps(rgbd_preflight, ensure_ascii=False, indent=2))
            return
    elif a.preflight_only:
        ap.error('--preflight-only requires --mode rgbd or rgbd_gyro')
    if not all((a.leap, a.weights, a.out)):
        ap.error('Inference requires --leap, --weights and --out; CPU input checks use --preflight-only')
    global torch
    import torch
    ray_calibration=None
    ray_counts=dict(raw_candidates=0,common_valid=0,removed_nonphysical=0,frames=0)
    if a.stereo_ray_calibration:
        if (a.mode!='stereo' or a.tracker!='cached' or a.initial_depth_seed is None or a.stereo_depth_scale!=1.
                or a.adaptive_scale_schedule or a.depth_prior_policy!='baseline' or a.ba_selection!='none'):
            ap.error('Ray calibration requires cached stereo, explicit seed, scale1, raw priors and no IMU/selector/adaptive scale')
        from stereo_ray_calibration import RayCalibration
        import hashlib
        payload=json.load(open(a.stereo_ray_calibration))
        if hashlib.sha256(open(f'{a.asl}/intrinsics.yaml','rb').read()).hexdigest()!=payload['prepared_intrinsics_SHA256']:
            ap.error('Ray calibration does not match unchanged prepared images/intrinsics')
        ray_calibration=RayCalibration(payload)
    elif a.stereo_ray_mode!='corrected':
        ap.error('Ray control requires --stereo-ray-calibration')
    if a.stop_after_seconds is not None and (a.tracker!='cached' or not np.isfinite(a.stop_after_seconds) or a.stop_after_seconds<=0):
        ap.error('Processing stop is restricted to cached replay and positive seconds')
    scale_schedule=None
    scale_payload=None
    if a.adaptive_scale_schedule:
        if (a.mode!='stereo' or a.tracker!='cached' or a.initial_depth_seed is None or
                a.stereo_depth_scale!=1. or a.depth_prior_policy!='baseline' or a.ba_selection!='none'):
            ap.error('Adaptive scale requires cached stereo, explicit bootstrap seed, raw scale1, baseline priors and no selector/joint IMU')
        from adaptive_scale import ScaleSchedule
        from frontends import dataset_identity
        scale_payload=json.load(open(a.adaptive_scale_schedule))
        scale_schedule=ScaleSchedule(scale_payload)
        if scale_payload.get('dataset_identity')!=dataset_identity(a.asl) or scale_payload.get('input_stride')!=a.stride:
            ap.error('Adaptive schedule dataset/stride mismatch')
    if not np.isfinite(a.stereo_depth_scale) or not .5<=a.stereo_depth_scale<=2.:
        ap.error('--stereo-depth-scale must be finite in [.5,2]')
    if a.stereo_depth_scale!=1. and (a.tracker!='cached' or a.initial_depth_seed is None or a.mode=='mono' or a.depth_prior_policy!='baseline'):
        ap.error('Depth-calibration control requires cached stereo, explicit initial depth seed and baseline prior policy')
    if (a.mode == 'stereo_imu') != bool(a.imu_config):
        ap.error('--imu-config is required exactly when --mode stereo_imu is selected')
    if not np.isfinite(a.imu_start_seconds) or not 0<=a.imu_start_seconds<=60 or (a.imu_start_seconds and a.mode!='stereo_imu'):
        ap.error('--imu-start-seconds requires stereo_imu and a finite delay in [0,60]')
    if a.tracker != "leap" and a.track_filter != "common":
        ap.error("CoTracker/cached runs require explicit --track-filter common")
    if a.tracker == "cotracker3" and not (a.cotracker and a.cotracker_weights):
        ap.error("CoTracker3 requires its checkout and checkpoint")
    if a.select == "superpoint" and not (a.superpoint and a.superpoint_weights):
        ap.error("SuperPoint requires its checkout and checkpoint")
    if (a.select == "cached" or a.tracker == "cached") and not a.points_in:
        ap.error("Cached source points must be provided")
    if a.tracker == "cached" and not a.cache_in:
        ap.error("Cached tracking measurements must be provided")
    if a.fp8 and a.tracker != "leap":
        ap.error("FP8 is outside this frontend comparison")
    if a.depth_prior_policy!="baseline" and (a.tracker!="cached" or a.mode=="mono"):
        ap.error("Depth-prior ablations require cached observations and stereo mode")
    if a.depth_prior_policy=='robust1' and a.ba_selection!='none':
        ap.error('Robust depth-prior diagnosis does not combine with a BA track selector')
    if a.ba_iters is not None and not 1<=a.ba_iters<=64:ap.error('BA iteration count must be between1 and64')
    if a.cuda_memory_limit_mib is not None:
        total=torch.cuda.get_device_properties(0).total_memory
        if not 128<=a.cuda_memory_limit_mib<=total//1024**2:
            ap.error('Allocator cap must be between128 MiB and physical CUDA memory')
        torch.cuda.set_per_process_memory_fraction(a.cuda_memory_limit_mib*1024**2/total,device=0)
    if a.cpu_threads is not None:
        torch.set_num_threads(a.cpu_threads)
        cv2.setNumThreads(a.cpu_threads)
    os.makedirs(a.out, exist_ok=True)
    if a.deterministic_ba:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    shims(deterministic=a.deterministic_ba)
    sys.path.insert(0, a.leap); sys.path.insert(0, f"{a.leap}/main")
    from omegaconf import OmegaConf
    import main.leapvo as LV
    import main.backend.ba as ba_mod
    from main.backend.lietorch import SE3
    use_frontends = (a.tracker != "leap" or a.track_filter == "common" or
                     a.select in ("superpoint", "cached") or a.save_front_cache)
    if use_frontends:
        from frontends import install_tracker, install_queries
        frontend_identity = install_tracker(LV, a, torch)
    if a.seed is not None:
        import random
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        torch.cuda.manual_seed_all(a.seed)
    LV.LEAPVisualizer = NoVis
    torch.backends.cudnn.benchmark = False
    torch.cuda.empty_cache = lambda: None                    # upstream calls it every frame: a sync + allocator flush

    I = yaml.safe_load(open(f"{a.asl}/intrinsics.yaml"))
    fx, fy, cx, cy = I["fx"], I["fy"], I["cx"], I["cy"]
    Bm = None if rgbd is not None else I["baseline_m"]
    if I.get('T_imu_rect') is None:
        if a.output_frame != 'camera' or a.mode not in ('mono', 'stereo', 'rgbd'):
            raise ValueError('Unverified camera/IMU calibration: only camera-frame, no-IMU output is permitted')
        T_imu_rect = np.eye(4)  # unused IMU transform; output is explicitly the camera
    else:
        T_imu_rect = np.array(I["T_imu_rect"], float)
    T_rect_imu = np.linalg.inv(T_imu_rect)
    R_rB = T_rect_imu[:3, :3]
    zmax = a.z_max if rgbd is not None else (a.z_max or fx * Bm / 2.0)
    mav = f"{a.asl}/mav0"
    rows = ([(str(stamp), image) for stamp, image in rgbd_rows] if rgbd is not None else
            [l.strip().split(",") for l in open(f"{mav}/cam0/data.csv") if l.strip() and l[0] != "#"])
    if rgbd is None:
        rows = rows[::a.stride]
    t = np.array([int(r[0]) for r in rows]) / 1e9
    if scale_schedule is not None and abs(t[0]-scale_payload['origin_absolute_s'])>1e-6:
        raise ValueError('Adaptive schedule clock origin mismatch')
    if a.t_max and rgbd is None:
        keep = t < t[0] + a.t_max; t = t[keep]; rows = [r for r, k in zip(rows, keep) if k]
    if a.max_frames is not None:
        if a.max_frames < 12:
            raise ValueError("--max-frames must be at least 12")
        rows, t = rows[:a.max_frames], t[:a.max_frames]
    gyro = None
    if a.mode != 'rgbd':
        imu = np.loadtxt(f"{mav}/imu0/data.csv", delimiter=",", comments="#")
        gyro = Gyro(imu[:, 0] / 1e9, imu[:, 1:4], still_s=2.0)
    joint_imu = None
    if a.mode == 'stereo_imu':
        from joint_imu import JointIMU
        imu_config = yaml.safe_load(open(a.imu_config))
        joint_imu = JointIMU.from_config(imu, T_rect_imu, imu_config, a.out)
        joint_imu.stream.segments(float(t[0]), float(t[-1]))
        joint_imu.save([])

    cfg = OmegaConf.load(f"{a.leap}/configs/demo.yaml")
    if a.ba_iters is not None:cfg.slam.ITER=a.ba_iters
    if a.track_filter == "common":
        for field in ("STATIC_THRESHOLD", "CONF_THRESHOLD"):
            if field in cfg.slam:
                del cfg.slam[field]
    cfg.model.init_dir = a.weights
    grid = int(round(a.patches ** 0.5))
    assert grid * grid == a.patches, f"--patches {a.patches}: must be a perfect square (one point per grid cell)"
    cfg.slam.PATCHES_PER_FRAME, cfg.slam.PATCH_GEN = a.patches, f"grid_grad_{grid}"
    cfg.slam.BUFFER_SIZE = a.buffer or int(2 ** np.ceil(np.log2(len(t) + 64)))
    cfg.data.savedir, cfg.data.name = a.out, "run"
    cfg.save_video = cfg.save_plot = False
    H, Wd = I["height"], I["width"]
    sgbm = None
    if rgbd is None:
        ndisp = int(np.clip(np.ceil(fx * Bm / Z_MIN / 16) * 16, 64, 128))
        sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=ndisp, blockSize=5, P1=8 * 25, P2=32 * 25, uniquenessRatio=10,
                                     speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    sgbm_right=None
    if a.depth_prior_policy in ("lr1","random_lr1"):
        from depth_policy import stereo_matcher,left_right_gate
        sgbm_right=stereo_matcher(cv2,ndisp,right=True)
    slam = LV.LEAPVO(cfg, ht=H, wd=Wd)
    slam.rotation_imu = slam.graph_imu = slam.gyro_bias_ba = None
    if a.gyro_bias_ba_config:
        from gyro_bias_ba import GyroBiasBA
        slam.gyro_bias_ba=GyroBiasBA(a.gyro_bias_ba_config,t,a.out)
    if a.rotation_imu_config:
        from imu_rotation import RotationPrior
        slam.rotation_imu=RotationPrior(a.rotation_imu_config,t,a.out)
    if a.graph_imu_config:
        from graph_vio import GraphVIO
        slam.graph_imu=GraphVIO(a.graph_imu_config,t,a.out)
    if a.graph_gyro_config:
        from gyro_bias_graph import GyroVisualGraph
        gyro_graph_class=GyroVisualGraph
        if json.load(open(a.graph_gyro_config)).get('visual_factor_backend')=='native_stereo':
            from native_stereo_gyro import NativeStereoGyroGraph
            gyro_graph_class=NativeStereoGyroGraph
        slam.graph_imu=gyro_graph_class(a.graph_gyro_config,t,a.out)
    slam.image_track_refiner=None
    if a.track_image_refine:
        from track_image_refine import ImageTrackRefiner
        def refinement_image(frame):
            image=cv2.imread(f"{mav}/cam0/data/{rows[frame][1]}",cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape!=(H,Wd):
                raise ValueError(f'Image-refinement input/calibration mismatch at frame {frame}')
            return image
        slam.image_track_refiner=ImageTrackRefiner(refinement_image,os.path.join(a.out,'image_refinement'))
    if a.rgbd_depth_observations == 'tracked':
        from temporal_depth import TrackedDepth

        from collections import OrderedDict
        recent_depth = OrderedDict()
        depth_reuse = dict(hits=0, misses=0)

        def tracked_depth_map(frame):
            if not 0 <= frame < len(rows):
                raise ValueError('Tracked-depth frame is outside the selected camera timeline')
            stamp, name = rows[frame]
            if frame in recent_depth:
                depth_reuse["hits"] += 1
                return recent_depth.pop(frame)
            depth_reuse["misses"] += 1
            return rgbd.load(int(stamp), name)

        slam.tracked_depth = TrackedDepth(tracked_depth_map,
            cache_frames=a.track_depth_cache_frames, huber_sigma=a.track_depth_huber_sigma,
            max_precision=a.depth_max_precision, timestamps=t,
            out=a.out, dump_history=a.dump_track_depth)
    if track_gyro is not None:
        from gyro_tracks import GyroTrackFilter
        slam.gyro_track_filter = GyroTrackFilter(track_gyro,t,[fx,fy,cx,cy],(H,Wd),
            slam.tracked_depth.sample,a.patches,config=track_gyro_geometry,
            out=a.out,dump=a.dump_track_gyro)
        with open(os.path.join(a.out,'track_gyro_config.json'),'w') as stream:
            json.dump(track_gyro_payload,stream,indent=2)
    if scale_schedule is not None:
        slam.scale_schedule=scale_schedule
        slam.adaptive_log_scale=0.
        slam.scale_out=a.out
    slam.depth_prior_policy=a.depth_prior_policy;slam.stereo_fB=fx*Bm if Bm is not None else None
    if a.dump_ba_every:
        if a.dump_ba_every < 1:
            raise ValueError("--dump-ba-every must be nonnegative")
        from ba_audit import BARecorder
        slam.ba_auditor = BARecorder(os.path.join(a.out, "ba_audit"), a.dump_ba_every)
        tracking_recorder = BARecorder(os.path.join(a.out, "tracking_audit"), a.dump_ba_every)

        def record_tracking(data):
            frame = int(data["fid"])
            # Tracking refreshes only on keyframes. With the default even
            # interval, the last prediction is one frame before the BA capture.
            offset = frame % a.dump_ba_every
            if offset not in (0, a.dump_ba_every - 1):
                return
            capture_slot = frame if offset == 0 else frame + 1
            fields = {k: data[k] for k in ("queries", "weights", "targets", "vis_label", "static_label", "conf_label", "coords_vars")
                      if data.get(k) is not None}
            tracking_recorder.record(capture_slot, prediction_frame=frame,
                                     window_start=slam.n - len(slam.local_window),
                                     image_shape=np.asarray([H, Wd]), **fields)
        slam.visualizer.add_track = record_tracking
    if a.select in ("grad", "corner"):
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
    if use_frontends:
        install_queries(slam, a, LV, torch, frontend_identity)
        from confidence_depth import configure_slam
        configure_slam(slam,a)
    if a.ba_selection!="none" and not use_frontends:
        ap.error("BA selection requires a configured frontend")
    slam.ba_selection=a.ba_selection;slam.ba_points_per_frame=a.ba_points_per_frame;slam.selection_seed=a.seed or 0
    slam.selection_out=a.out
    slam.depth_prior = a.mode != "mono"
    slam.gyro_prior = a.mode in ("stereo_gyro", "rgbd_gyro")
    slam.joint_imu = joint_imu
    slam.imu_start_seconds=a.imu_start_seconds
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
    network_core = getattr(slam.network, "model", slam.network)
    for field, key in (("fnet", "fnet"), ("updateformer", "former")):
        component = getattr(network_core, field, None)
        if component is not None:
            component.forward = timed(component.forward, key)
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
    slam.joint_revision_model=None
    if a.joint_measurement_config:
        from revision_model import RevisionModel
        from temporal_depth import geometry
        with open(a.joint_measurement_config) as stream: measurement_config=json.load(stream)
        slam.joint_revision_model=RevisionModel(slam,measurement_config,depth_geometry=geometry,
            out=a.out,edge_relative=a.depth_edge_relative)
    LV.BA = timed(make_ba(ba_mod, slam), "ba")
    w_d = None if rgbd is not None else (fx * Bm / SIGMA_DISP_PX) ** 2 * a.stereo_depth_scale**2
    state = {}
    base_init_motion = slam.init_motion

    def init_motion():
        n = slam.n                                           # index of the frame just added
        if a.initial_depth_seed is not None and not slam.is_initialized:
            generator = torch.Generator(device="cuda").manual_seed(a.initial_depth_seed + n)
            slam.patches_[n, :, 2] = torch.rand((M, slam.P, slam.P), generator=generator, device="cuda") / a.stereo_depth_scale
        if slam.depth_prior:
            xy = slam.patches_[n, :, :2, 0, 0].round().long()
            xs, ys = xy[:, 0].clamp(0, Wd - 1), xy[:, 1].clamp(0, H - 1)
            invd = state["invd"][ys, xs]
            ok = torch.isfinite(invd) & (invd > 1.0 / zmax) & (invd < 1.0 / Z_MIN)
            # Retain exactly the raw-disparity validity gate and query set.
            from depth_calibration import calibrated_depth_prior
            invd,_ = calibrated_depth_prior(invd,1.,a.stereo_depth_scale)
            if hasattr(slam,"frontend_query_valid"):
                ok &= slam.frontend_query_valid[n]
            prior_weight=(state['depth_precision'][ys, xs] if getattr(a, 'depth_source', 'sgbm') == 'registered' else w_d)
            if ray_calibration is not None:
                cpu=lambda value:value.detach().cpu().numpy()
                pixel=torch.stack((xs,ys),dim=-1)
                adjusted,valid,precision,diagnostics=ray_calibration.apply(cpu(pixel),cpu(invd),cpu(ok),a.stereo_ray_mode)
                invd=torch.as_tensor(adjusted,device=invd.device,dtype=invd.dtype)
                ok=torch.as_tensor(valid,device=ok.device,dtype=torch.bool)
                prior_weight=w_d*torch.as_tensor(precision,device=invd.device,dtype=invd.dtype)
                for key in ('raw_candidates','common_valid','removed_nonphysical'):ray_counts[key]+=diagnostics[key]
                ray_counts['frames']+=1
                with open(os.path.join(a.out,'stereo_ray_diagnostics.jsonl'),'a') as stream:
                    stream.write(json.dumps(dict(frame=n,variant=a.stereo_ray_mode,**diagnostics))+'\n')
            slam.patches_[n, ok, 2] = invd[ok].view(-1, 1, 1)
            slam.dprior_[n * M:(n + 1) * M] = torch.where(ok, invd, torch.zeros_like(invd))
            prior_ok=ok
            if a.depth_prior_policy!="baseline":
                from depth_policy import point_prior_gate
                pixel_gate=state['prior_gate'][ys,xs].detach().cpu().numpy() if a.depth_prior_policy!='robust1' else np.ones(M,dtype=bool)
                selected=point_prior_gate(ok.detach().cpu().numpy(),pixel_gate,a.depth_prior_policy,(a.seed or 0)+n+1000003)
                prior_ok=torch.as_tensor(selected,device='cuda')
                slam.frontend_stats.setdefault('depth_prior_candidates',0)
                slam.frontend_stats.setdefault('depth_prior_kept',0)
                slam.frontend_stats['depth_prior_candidates']+=int(ok.sum())
                slam.frontend_stats['depth_prior_kept']+=int(prior_ok.sum())
                with open(os.path.join(a.out,'depth_prior_counts.jsonl'),'a') as stream:
                    stream.write(json.dumps(dict(frame=n,candidates=int(ok.sum()),kept=int(prior_ok.sum()),
                        kept_slots=np.flatnonzero(selected).tolist()))+'\n')
            slam.dprior_w_[n * M:(n + 1) * M] = prior_ok.float() * prior_weight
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
        """Image plus metric inverse-depth provider; RGB-D never reads cam1."""
        L = cv2.imread(f"{mav}/cam0/data/{rows[k][1]}", cv2.IMREAD_COLOR if a.image_channels == 'rgb' else cv2.IMREAD_GRAYSCALE)
        if L is None or L.shape[:2] != (H, Wd):
            raise ValueError(f'Invalid cam0 input at frame {k}')
        if a.image_channels == 'rgb':
            L = cv2.cvtColor(L, cv2.COLOR_BGR2RGB)
        if not slam.depth_prior:
            return L, None, None
        if a.depth_source == 'registered':
            invd, precision = rgbd.load(int(rows[k][0]), rows[k][1])
            return L, invd, precision
        Rr = cv2.imread(f"{mav}/cam1/data/{rows[k][1]}", cv2.IMREAD_GRAYSCALE)
        gray = cv2.cvtColor(L, cv2.COLOR_RGB2GRAY) if L.ndim == 3 else L
        d = sgbm.compute(gray, Rr).astype(np.float32) / 16.0
        gate=None
        if sgbm_right is not None:
            dr=sgbm_right.compute(Rr,gray).astype(np.float32)/16.
            gate,_=left_right_gate(d,dr,ndisp,tolerance=1.)
        elif a.depth_prior_policy=='min_disp4':gate=d>=4.
        d[d <= 0.5] = np.nan
        return L, d / (fx * Bm), gate

    pool = cf.ThreadPoolExecutor(1)
    nxt = pool.submit(load, 0)
    T0, n_ok = time.time(), 0
    processing_count=processing_frame_count(t,a.stop_after_seconds)
    packet_output=None
    for k in range(processing_count):
        L, invd, prior_gate = nxt.result()
        if (a.rgbd_depth_observations == 'tracked' and a.depth_source == 'registered'
                and invd is not None and prior_gate is not None):
            recent_depth[k] = (invd, prior_gate)
            while len(recent_depth) > 4:
                recent_depth.popitem(last=False)
        if k + 1 < processing_count:
            nxt = pool.submit(load, k + 1)
        if invd is not None:
            state["invd"] = torch.as_tensor(invd, device="cuda")
        if prior_gate is not None:
            field = 'depth_precision' if a.depth_source == 'registered' else 'prior_gate'
            state[field] = torch.as_tensor(prior_gate, device='cuda')
        if k > 0 and gyro is not None:
            RB = gyro.rel(np.array([t[k - 1]]), np.array([t[k]]))[0]          # body k in body k-1
            Rc = R_rB @ RB @ R_rB.T                                            # camera k in camera k-1: R_{c(k-1) <- c(k)}
            state["Rrel"] = torch.as_tensor(Rc.T, dtype=torch.float, device="cuda")   # R_{c(k) <- c(k-1)} = R_j R_i^T
        channels = np.moveaxis(L, -1, 0) if L.ndim == 3 else np.repeat(L[None], 3, 0)
        img = torch.as_tensor(channels, device="cuda")
        slam(float(t[k]), img, torch.as_tensor([fx, fy, cx, cy], dtype=torch.float, device="cuda"))
        if a.graph_gyro_config:
            slam.graph_imu.emit_current(float(t[k]),output_frame=a.output_frame)
        if (a.emit_packet_poses and getattr(slam,'frontend_prediction_frame',None)==k+1
                and len(slam.local_window)>=slam.S and slam.is_initialized):
            from scipy.spatial.transform import Rotation as PacketRotation
            stamp=float(slam.tlist[int(slam.tstamps_[slam.n-1].item())])
            if abs(stamp-float(t[k]))>1e-8:raise ValueError('Packet pose is not the current camera')
            T_packet=SE3(slam.poses_[slam.n-1:slam.n]).inv().matrix()[0].detach().cpu().numpy()
            if a.output_frame=='imu':T_packet=T_packet@T_rect_imu
            row=np.r_[t[k],T_packet[:3,3],PacketRotation.from_matrix(T_packet[:3,:3]).as_quat()]
            if not np.isfinite(row).all():raise FloatingPointError('Nonfinite emitted native visual pose')
            if packet_output is None:packet_output=open(os.path.join(a.out,'packet_as_emitted.txt'),'x',buffering=1)
            packet_output.write(' '.join(f'{v:.10f}' for v in row)+'\n')
        n_ok += 1
        if k % 200 == 0:
            if slam.joint_imu is not None:
                slam.joint_imu.save(slam.tlist)
                np.savez_compressed(f'{a.out}/imu_pose_progress.npz',t=np.asarray(slam.tlist),
                    poses_cw=slam.poses_[:slam.n].detach().cpu().numpy())
            el = time.time() - T0
            print(f"frame {k}/{len(rows)}  {el:.0f} s  {el / (k + 1):.2f} s/frame  net {tm['net']:.0f} s  ba {tm['ba']:.0f} s",
                  flush=True)
    pool.shutdown()
    if packet_output is not None:packet_output.close()
    if a.dump_tracks:
        harvest(torch.ones_like(slam.kk, dtype=torch.bool))                     # edges still in the window at the end
        nM = slam.n * M
        pc = slam.patches_[:slam.n, :, :, slam.P // 2, slam.P // 2]              # (n, M, 3): u, v, inverse depth
        prior_dump = dict(invd_prior=slam.dprior_[:nM].view(-1, M).cpu().numpy(),
                          depth_ok=(slam.dprior_w_[:nM] > 0).view(-1, M).cpu().numpy(), depth_source=a.depth_source)
        if rgbd is None:
            prior_dump.update(invd_stereo=prior_dump['invd_prior'], stereo_ok=prior_dump['depth_ok'])
        np.savez_compressed(f"{a.out}/tracks.npz", uv=pc[..., :2].cpu().numpy(), invd=pc[..., 2].cpu().numpy(), **prior_dump,
                            **{k: v[:nM].view(-1, M).cpu().numpy() for k, v in acc.items()},
                            edges=torch.cat(edges).numpy() if edges else np.zeros((0, 7), np.float32),
                            frame_file=np.array([r[1] for r in rows[:slam.n]]), raw_index=np.arange(slam.n) * a.stride,
                            t=np.asarray(t[:slam.n]), fx=fx, baseline=np.nan if Bm is None else Bm, M=M, stride=a.stride)
    wall = time.time() - T0
    if slam.rotation_imu is not None:slam.rotation_imu.save()
    if slam.graph_imu is not None:slam.graph_imu.save()
    if slam.gyro_bias_ba is not None:slam.gyro_bias_ba.save()
    if slam.joint_imu is not None:
        slam.joint_imu.save(slam.tlist)
    G = SE3(slam.poses_[:slam.n]).inv().matrix().cpu().numpy()                # T_wc
    T_wb = G if a.output_frame == 'camera' else G @ T_rect_imu                    # explicitly recorded output frame
    from scipy.spatial.transform import Rotation as Rot
    q = Rot.from_matrix(T_wb[:, :3, :3]).as_quat()
    with open(f"{a.out}/traj_tum.txt", "w") as f:
        for i in range(slam.n):
            ts = slam.tlist[slam.tstamps_[i].item()]
            f.write(f"{ts:.9f} " + " ".join(f"{x:.6f}" for x in T_wb[i, :3, 3]) + " " + " ".join(f"{x:.7f}" for x in q[i]) + "\n")
    json.dump(dict(mode=a.mode, depth_source=a.depth_source, output_frame=a.output_frame,
                   image_refinement=(slam.image_track_refiner.summary if slam.image_track_refiner is not None else None),
                   rotation_imu=slam.rotation_imu.summary if slam.rotation_imu is not None else None,
                   graph_imu=slam.graph_imu.summary if slam.graph_imu is not None else None,
                   gyro_bias_ba=slam.gyro_bias_ba.summary if slam.gyro_bias_ba is not None else None,
                   joint_measurement_model=slam.joint_revision_model.summary if slam.joint_revision_model is not None else None,
                   image_channels=a.image_channels,
                   depth_uncertainty=(dict(assumed=True,**rgbd.identity) if rgbd is not None else None),
                   rgbd_preflight=rgbd_preflight,
                   depth_reuse=depth_reuse if a.rgbd_depth_observations == 'tracked' else None,
                   depth_observations=a.rgbd_depth_observations,
                   tracked_depth=(slam.tracked_depth.summary if hasattr(slam, 'tracked_depth') else None),
                   track_gyro=(dict(config=track_gyro_payload,summary=slam.gyro_track_filter.summary,
                       use='derived observation weights only; no pose seed/IMU BA factor') if track_gyro is not None else None),
                   stride=a.stride, frames=n_ok, wall_s=wall, s_per_frame=wall / max(n_ok, 1), z_max=zmax,
                   baseline_m=Bm, fx=fx, sigma_disp_px=SIGMA_DISP_PX if rgbd is None else None,
                   gyro_sigma_rad=a.gyro_sigma, buffer=N, fp16=int(a.fp16), fp8=int(a.fp8), n_fp8_linear=n_fp8, patches=a.patches, select=a.select,
                   t_net_s=tm["net"], t_ba_s=tm["ba"], t_other_s=wall - tm["net"] - tm["ba"],
                   t_fnet_s=tm["fnet"], t_former_s=tm["former"], gpu=torch.cuda.get_device_name(0),
                   max_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                   cuda_allocator_limit_mib=a.cuda_memory_limit_mib,
                   stereo_depth_scale=a.stereo_depth_scale,
                   stereo_ray_calibration=dict(variant=a.stereo_ray_mode,config=ray_calibration.payload,counts=ray_counts) if ray_calibration is not None else None,
                   processing_stop_seconds=a.stop_after_seconds,
                   adaptive_scale=dict(schedule=a.adaptive_scale_schedule,reference='uncorrected_frozen_stereo',
                       final_log_scale=slam.adaptive_log_scale,config=scale_payload['config']) if scale_schedule is not None else None,
                   imu_start_seconds=a.imu_start_seconds,
                   gyro_bias=gyro.bias.tolist() if gyro is not None else None, tracker=a.tracker, track_filter=a.track_filter, deterministic_ba=a.deterministic_ba,
                   depth_prior_policy=a.depth_prior_policy,
                   ba_iters=int(cfg.slam.ITER),
                   joint_imu=dict(config=slam.joint_imu.config, steps=slam.joint_imu.steps,
                       marginalized_edges=slam.joint_imu.marginalized_edges,
                       gravity_world=slam.joint_imu.gravity.tolist(),
                       max_camera_quaternion_norm_error=getattr(slam.joint_imu,'max_camera_quaternion_norm_error',0.),
                       past_pose_uncertainty=('window-local; expired IMU factors discarded; first active pose conditioned; not full visual marginalization'
                           if slam.joint_imu.boundary_policy=='window_local' else 'conditioned; not full visual marginalization'),
                       boundary_policy=slam.joint_imu.boundary_policy,
                       auxiliary_policy=slam.joint_imu.auxiliary_policy) if slam.joint_imu is not None else None,
                   frontend=getattr(slam, "frontend_stats", None)), open(f"{a.out}/run_stats.json", "w"), indent=1)
    print(f"done: {n_ok} frames, {wall:.0f} s, {wall / max(n_ok, 1):.2f} s/frame -> {a.out}/traj_tum.txt", flush=True)


if __name__ == "__main__":
    main()
