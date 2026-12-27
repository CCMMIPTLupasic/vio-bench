import math,os,json,time
import numpy as np
import torch
def joint_imu_active(slam, n):
    if getattr(slam, 'joint_imu', None) is None:
        return False
    return slam.tlist[n - 1] - slam.tlist[0] >= getattr(slam, 'imu_start_seconds', 0.0)

def make_ba(ba_mod, slam):
    """Upstream BA (main/backend/ba.py) with the stereo inverse-depth prior and the gyro rotation prior."""
    (safe_scatter_add_mat, safe_scatter_add_vec) = (ba_mod.safe_scatter_add_mat, ba_mod.safe_scatter_add_vec)
    (block_matmul, block_solve, disp_retr, pose_retr) = (ba_mod.block_matmul, ba_mod.block_solve, ba_mod.disp_retr, ba_mod.pose_retr)
    (pops, kernel_w) = (ba_mod.pops, ba_mod.compute_kernel_weight)
    from native_joint_time import retained_camera_times

    def BA(poses, patches, intrinsics, targets, weights, lmbda, ii, jj, kk, bounds, ep=100.0, PRINT=False, fixedp=1, structure_only=False, loss='trivial'):
        audit = getattr(slam, 'ba_auditor', None)
        revision = getattr(slam, 'joint_revision_model', None)
        if revision is not None:
            if structure_only:
                raise ValueError('Revision model requires a shared pose/depth solve')
            (ii, jj, kk, targets, weights) = revision.select(ii, jj, kk, targets, weights)
        input_weights = weights
        gyro_track_weights = None
        if getattr(slam, 'gyro_track_filter', None) is not None:
            gyro_track_weights = slam.gyro_track_filter.weights(kk, jj).to(weights.dtype)[None, :, None]
            weights = weights * gyro_track_weights
        b = 1
        n = max(ii.max().item(), jj.max().item()) + 1
        imu_active = joint_imu_active(slam, n)
        scale_schedule = getattr(slam, 'scale_schedule', None)
        scale_packet = scale_schedule.at(float(slam.tlist[n - 1] - slam.tlist[0])) if scale_schedule is not None else None
        scale_active = bool(scale_packet and scale_packet['apply'])
        scale_ell = getattr(slam, 'adaptive_log_scale', 0.0)
        (coords, v, (Ji, Jj, Jz)) = pops.transform(poses, patches, intrinsics, ii, jj, kk, jacobian=True)
        p = coords.shape[3]
        r = targets - coords[..., p // 2, p // 2, :]
        v *= (r.norm(dim=-1) < 250).float()
        c = coords[..., p // 2, p // 2, :]
        v *= ((c[..., 0] > bounds[0]) & (c[..., 1] > bounds[1]) & (c[..., 0] < bounds[2]) & (c[..., 1] < bounds[3])).float()
        if revision is None:
            weights = weights * kernel_w(r, loss=loss)
        r = (v[..., None] * r).unsqueeze(dim=-1)
        weights = (v[..., None] * weights).unsqueeze(dim=-1)
        if getattr(slam, 'graph_imu', None) is not None and (not structure_only):
            return slam.graph_imu.update(poses, patches, intrinsics, targets, weights[..., 0], ii, jj, kk, slam)
        if getattr(slam, 'ba_selection', 'none') != 'none' and int(slam.counter) >= 16 and (n > fixedp):
            prediction = int(getattr(slam, 'frontend_prediction_frame', slam.counter))
            if getattr(slam, 'selection_prediction', None) != prediction:
                from information_selector import point_schur_blocks, choose_tracks
                t_select = time.perf_counter()
                point_ids = torch.unique(kk, sorted=True)
                cpu = lambda x: x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
                blocks = point_schur_blocks(cpu(ii), cpu(jj), cpu(kk), cpu(point_ids), cpu(Ji[0]), cpu(Jj[0]), cpu(Jz[0]), cpu(weights[0, ..., 0]), n, fixedp, cpu(slam.dprior_w_[point_ids]), cpu(lmbda))
                (keep, selection) = choose_tracks(blocks, cpu(point_ids), slam.M, slam.ba_points_per_frame, mode=slam.ba_selection, seed=slam.selection_seed + prediction)
                slam.selection_keep = torch.as_tensor(keep, device=kk.device, dtype=kk.dtype)
                slam.selection_prediction = prediction
                slam.frontend_stats.setdefault('selection_updates', 0)
                slam.frontend_stats['selection_updates'] += 1
                slam.frontend_stats.setdefault('selection_s', 0.0)
                slam.frontend_stats['selection_s'] += time.perf_counter() - t_select
                slam.frontend_stats['last_selection'] = selection
                slam.frontend_stats.setdefault('selection_count_sum', 0)
                slam.frontend_stats['selection_count_sum'] += len(keep)
                with open(os.path.join(slam.selection_out, 'selection.jsonl'), 'a') as stream:
                    stream.write(json.dumps(dict(frame=int(slam.counter), prediction=prediction, point_ids=keep.tolist(), **selection)) + '\n')
            weights = weights * torch.isin(kk, slam.selection_keep)[None, :, None, None]
        audit_payload = None
        if audit is not None and (not structure_only) and (n > fixedp) and (int(slam.counter) % audit.every == 0):
            point_ids = torch.unique(kk, sorted=True)
            audit_payload = dict(ii=ii, jj=jj, kk=kk, point_ids=point_ids, poses_cw=poses.data[0, :n], intrinsics=intrinsics[0, :n], timestamps=retained_camera_times(slam, n), point_uvrho=patches[0, point_ids, :, p // 2, p // 2], targets=targets[0], projection=c[0], base_weights=input_weights[0], effective_weights=weights[0, ..., 0], residual=r[0, ..., 0], Ji=Ji[0], Jj=Jj[0], Jz=Jz[0], depth_prior_weight=slam.dprior_w_[point_ids] if slam.depth_prior else torch.zeros_like(point_ids, dtype=torch.float), depth_prior=slam.dprior_[point_ids], lmbda=lmbda, n_poses=n, fixedp=fixedp, ep=ep, lm=0.0001, gyro_prior=slam.gyro_prior, joint_imu=imu_active)
            if scale_active:
                audit_payload.update(adaptive_scale=True, adaptive_log_scale=scale_ell, scale_prior_mean=scale_packet['fused_log_mean'], scale_prior_sigma=scale_packet['fused_log_sigma'])
        tracked_depth = getattr(slam, 'tracked_depth', None)
        if revision is not None:
            (r, Ji, Jj, Jz, weights) = revision.rows(poses, patches, intrinsics, r[..., 0], Ji, Jj, Jz, v)
        elif tracked_depth is not None:
            (dr, dJi, dJj, dJz, dw) = tracked_depth.rows(poses, patches, intrinsics, targets, weights, ii, jj, kk, frame=int(getattr(slam, 'frontend_prediction_frame', slam.counter)), birth_weights=slam.dprior_w_[kk] if slam.depth_prior else None)
            if gyro_track_weights is not None:
                dw = dw * gyro_track_weights.unsqueeze(-1)
            r = torch.cat([r, dr], dim=2)
            weights = torch.cat([weights, dw], dim=2)
            Ji = torch.cat([Ji, dJi], dim=2)
            Jj = torch.cat([Jj, dJj], dim=2)
            Jz = torch.cat([Jz, dJz], dim=2)
        (wJiT, wJjT, wJzT) = ((weights * J).transpose(2, 3) for J in (Ji, Jj, Jz))
        (Bii, Bij, Bji, Bjj) = (torch.matmul(a, bb) for (a, bb) in ((wJiT, Ji), (wJiT, Jj), (wJjT, Ji), (wJjT, Jj)))
        (Eik, Ejk) = (torch.matmul(wJiT, Jz), torch.matmul(wJjT, Jz))
        (vi, vj) = (torch.matmul(wJiT, r), torch.matmul(wJjT, r))
        (ii, jj) = (ii.clone() - fixedp, jj.clone() - fixedp)
        n = n - fixedp
        (kx, kk) = torch.unique(kk, return_inverse=True, sorted=True)
        m = len(kx)
        B = (safe_scatter_add_mat(Bii, ii, ii, n, n) + safe_scatter_add_mat(Bij, ii, jj, n, n) + safe_scatter_add_mat(Bji, jj, ii, n, n) + safe_scatter_add_mat(Bjj, jj, jj, n, n)).view(b, n, n, 6, 6)
        E = (safe_scatter_add_mat(Eik, ii, kk, n, m) + safe_scatter_add_mat(Ejk, jj, kk, n, m)).view(b, n, m, 6, 1)
        C = safe_scatter_add_vec(torch.matmul(wJzT, Jz), kk, m)
        vv = (safe_scatter_add_vec(vi, ii, n) + safe_scatter_add_vec(vj, jj, n)).view(b, n, 1, 6, 1)
        w = safe_scatter_add_vec(torch.matmul(wJzT, r), kk, m)
        if slam.depth_prior:
            dw = slam.dprior_w_[kx]
            d = patches[0, kx, 2, p // 2, p // 2]
            if revision is not None:
                dw = revision.birth(kx, d, slam.dprior_[kx], dw)
            if scale_active:
                scale_raw_weight = dw
                scale_raw_prior = slam.dprior_[kx]
                dw = dw * math.exp(2 * scale_ell)
                target_prior = scale_raw_prior * math.exp(-scale_ell)
            if getattr(slam, 'depth_prior_policy', 'baseline') == 'robust1':
                error_px = (slam.dprior_[kx] - d) * slam.stereo_fB
                dw = dw * torch.clamp(1.0 / error_px.abs().clamp_min(1e-06), max=1.0)
                if audit_payload is not None:
                    audit_payload['depth_prior_weight'] = dw
            C = C + dw.view(C.shape)
            w = w + (dw * ((target_prior if scale_active else slam.dprior_[kx]) - d)).view(w.shape)
        if getattr(slam, 'rotation_imu', None) is not None and n > 0:
            slam.rotation_imu.add(B, vv, poses, fixedp, n)
        if slam.gyro_prior and n > 0:
            gi = torch.arange(max(fixedp - 1, 0), fixedp + n - 1, device=B.device)
            gi = gi[slam.rot_ok_[gi]]
            if len(gi):
                Rm = slam.rot_R_[gi]
                Rw = quat2mat(poses.data[0, :, 3:7])
                Em = Rm.transpose(1, 2) @ Rw[gi + 1] @ Rw[gi].transpose(1, 2)
                e = 0.5 * torch.stack([Em[:, 2, 1] - Em[:, 1, 2], Em[:, 0, 2] - Em[:, 2, 0], Em[:, 1, 0] - Em[:, 0, 1]], -1)
                W = 1.0 / slam.gyro_sigma ** 2
                idx = (gi - fixedp, gi + 1 - fixedp)
                Js = (-Em, Rm.transpose(1, 2))
                g = torch.zeros(n + 1, 3, device=B.device)
                H = torch.zeros((n + 1) * (n + 1), 3, 3, device=B.device)
                for (x, Jx) in zip(idx, Js):
                    g.index_add_(0, x + 1, W * (Jx.transpose(1, 2) @ e[:, :, None])[..., 0])
                    for (y, Jy) in zip(idx, Js):
                        H.index_add_(0, (x + 1) * (n + 1) + y + 1, W * Jx.transpose(1, 2) @ Jy)
                vv[0, :, 0, 3:6, 0] -= g[1:]
                B[0, :, :, 3:6, 3:6] += H.view(n + 1, n + 1, 3, 3)[1:, 1:]
        if isinstance(lmbda, torch.Tensor):
            lmbda = lmbda.reshape(*C.shape)
        Q = 1.0 / (C + lmbda)
        EQ = E * Q[:, None]

        def rebuild_scale_snapshot():
            cpu = lambda value: value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
            return dict(ii=cpu(ii + fixedp), jj=cpu(jj + fixedp), kk=cpu(kx[kk]), point_ids=cpu(kx), Ji=cpu(Ji[0]), Jj=cpu(Jj[0]), Jz=cpu(Jz[0]), effective_weights=cpu(weights[0, ..., 0]), residual=cpu(r[0, ..., 0]), point_uvrho=np.column_stack([np.zeros((m, 2)), cpu(d)]), depth_prior=cpu(scale_raw_prior), depth_prior_weight=cpu(scale_raw_weight), n_poses=n + fixedp, fixedp=fixedp, ep=ep, lm=0.0001, lmbda=cpu(lmbda), frame=int(slam.counter), adaptive_log_scale=scale_ell, scale_prior_mean=scale_packet['fused_log_mean'], scale_prior_sigma=scale_packet['fused_log_sigma'])
        if structure_only or n == 0:
            if scale_active:
                from soft_scale import torch_scale_step
                empty = torch.zeros((1, 0, 0, 6, 6), device=Q.device, dtype=Q.dtype)
                (_, dZ, new_ell) = torch_scale_step(empty, torch.zeros((1, 0, 1, 6, 1), device=Q.device, dtype=Q.dtype), torch.zeros((1, 0, m, 6, 1), device=Q.device, dtype=Q.dtype), Q, w, d, scale_raw_prior, scale_raw_weight, scale_ell, scale_packet['fused_log_mean'], scale_packet['fused_log_sigma'], ep)
                slam.adaptive_log_scale = new_ell
                dZ = dZ.view(b, -1, 1, 1)
            else:
                dZ = (Q * w).view(b, -1, 1, 1)
        else:
            S = B - block_matmul(EQ, E.permute(0, 2, 1, 4, 3))
            y = vv - block_matmul(EQ, w.unsqueeze(dim=2))
            if revision is not None:
                revision.bind_objective(poses, patches, intrinsics, fixedp, E, Q, w, bounds=bounds, project=lambda *a: pops.transform(*a, jacobian=False, valid=True), pose_retract=pose_retr, depth_retract=disp_retr, block_matmul=block_matmul)
                slam.gyro_bias_ba.visual_energy = revision.energy
            if scale_active:
                from soft_scale import torch_scale_step
                (dX, dZ, new_ell) = torch_scale_step(S, y, E, Q, w, d, scale_raw_prior, scale_raw_weight, scale_ell, scale_packet['fused_log_mean'], scale_packet['fused_log_sigma'], ep, rebuild_snapshot=rebuild_scale_snapshot)
                slam.adaptive_log_scale = new_ell
                with open(os.path.join(slam.scale_out, 'adaptive_scale_iterations.jsonl'), 'a') as stream:
                    stream.write(json.dumps(dict(frame=int(slam.counter), **scale_packet, log_scale_before=scale_ell, log_scale_after=new_ell)) + '\n')
            elif imu_active:
                from joint_imu import torch_joint_step
                dX = torch_joint_step(slam.joint_imu, poses, slam.tlist, fixedp, S, y, ep)
            elif getattr(slam, 'gyro_bias_ba', None) is not None and slam.gyro_bias_ba.active(float(retained_camera_times(slam, n + fixedp)[-1])):
                from joint_imu import torch_joint_step
                dX = torch_joint_step(slam.gyro_bias_ba, poses, retained_camera_times(slam, n + fixedp), fixedp, S, y, ep)
                if revision is not None:
                    backend = slam.gyro_bias_ba
                    revision.record(backend.accepted_alpha, backend.visual_cost_before, backend.visual_cost_after, gyro=True)
            else:
                dX = block_solve(S, y, ep=ep, lm=0.0001)
                if revision is not None:
                    dX = revision.visual_step(dX)
            if not scale_active:
                alpha = revision.step_alpha if revision is not None else 1.0
                dZ = Q * (alpha * w - block_matmul(E.permute(0, 2, 1, 4, 3), dX).squeeze(dim=-1))
            dX = dX.view(b, -1, 6)
            dZ = dZ.view(b, -1, 1, 1)
        if audit_payload is not None:
            audit_payload['schema'] = np.asarray('tracked-depth3-native-Schur-v1' if getattr(slam, 'tracked_depth', None) is not None else 'visual2-native-Schur-v1')
            audit_payload.update(residual_augmented=r[0, ..., 0], effective_weights_augmented=weights[0, ..., 0], Ji_augmented=Ji[0], Jj_augmented=Jj[0], Jz_augmented=Jz[0], schur_S=S[0], schur_y=y[0], depth_E=E[0], depth_Q=Q[0], depth_w=w[0], joint_gyro=bool(getattr(slam, 'gyro_bias_ba', None) is not None and slam.gyro_bias_ba.active(float(retained_camera_times(slam, n + fixedp)[-1]))))
            audit.record(int(slam.counter), **audit_payload, delta_pose_gpu=dX[0], delta_depth_gpu=dZ.reshape(-1))
        (x, yy, disps) = patches.unbind(dim=2)
        disps = disp_retr(disps, dZ, kx).clamp(min=0.001, max=10.0)
        patches = torch.stack([x, yy, disps], dim=2)
        if not structure_only and n > 0:
            poses = pose_retr(poses, dX, fixedp + torch.arange(n))
        return (poses, patches)
    return BA
