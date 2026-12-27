"""One native measurement model for correlated tracker revisions and depth.

This component supplies residuals/Jacobians to the existing pose/depth Schur
solve. The gyro backend uses its exact nonlinear visual objective callback.
No completed trajectory is an estimator measurement and no CT3 query is moved.
"""

import json, math
from pathlib import Path
import numpy as np
import torch

try:
    from .revisions_torch import install_revision_buffer
    from .uncertainty import local_depth_geometry
    from .uncertainty_torch import conditional_whitener_torch, student_t_torch
except ImportError:
    from revisions_torch import install_revision_buffer
    from uncertainty import local_depth_geometry
    from uncertainty_torch import conditional_whitener_torch, student_t_torch


class RevisionModel:
    directional = 0.0
    axis_control = 0

    def __init__(self, slam, config, *, depth_geometry, out=None, edge_relative=0.1):
        c = dict(config)
        self.axis_rule = c.get("directional_rule", "split")
        if self.axis_rule not in ("split", "protect_cross", "protect_along"):
            raise ValueError("Invalid directional rule")
        self.directional_min_age = int(c.get("directional_min_age", 0))
        if self.directional_min_age < 0:
            raise ValueError("Invalid minimum age")
        self.directional = float(c.get("directional_fraction", 0.0))
        self.axis_control = int(c.get("directional_control", 0))
        if not (0 <= self.directional <= 1) or self.axis_control not in (0, 45):
            raise ValueError("Invalid directional configuration")
        self.nu = float(c.get("student_df", 4.0))
        self.sigma = float(c.get("pixel_sigma_floor", 1.0))
        self.backtracks = int(c.get("backtracking_steps", 12))
        self.edge_relative = float(edge_relative)
        if (
            not math.isfinite(self.nu)
            or self.nu <= 2
            or not math.isfinite(self.sigma)
            or self.sigma <= 0
            or not 1 <= self.backtracks <= 20
        ):
            raise ValueError(
                "Valid nominal noise scales and backtracking limit required"
            )
        self.slam = slam
        measure_packet = None
        enabled = c.get("packet_motion", False)
        if not isinstance(enabled, bool):
            raise ValueError("packet_motion must be a boolean")
        if enabled:
            if __package__:
                from .packet_motion import measure_packet
            else:
                from packet_motion import measure_packet
        self.membership = None
        self.buffer = install_revision_buffer(
            slam, sigma_floor_px=self.sigma, measure_packet=measure_packet
        )
        self.geometry = depth_geometry
        self.out = Path(out) if out else None
        self.data_version = -1
        self.steps = 0
        self.step_alpha = 1.0
        self.summary = dict(
            model="latest unique tracker revisions + correlated pixel/depth Student-t",
            nominal_scales=True,
            student_df=self.nu,
            confidence_used=False,
            corrected_queries_fed_to_tracker=False,
        )

        if self.directional:
            self.summary.update(
                directional_fraction=self.directional,
                directional_min_age=self.directional_min_age,
                directional_rule=self.axis_rule,
                directional_control=self.axis_control,
            )

    def select(self, ii, jj, kk, targets, weights):
        o = self.buffer.canonical()
        idx = o.indices
        if (
            len(kk) != len(self.buffer.raw_weights)
            or not torch.equal(kk, self.slam.kk)
            or not torch.equal(jj, self.slam.jj)
        ):
            raise ValueError("BA rows do not match the native measurement bank")
        self.o = o
        self.ii = ii[idx]
        self.jj = jj[idx]
        self.kk = kk[idx]
        self.targets = targets[:, idx]
        self.raw = self.buffer.raw_weights[idx]
        if not bool(((self.raw == 0) | (self.raw == 1)).all()) or not torch.equal(
            self.raw[:, 0], self.raw[:, 1]
        ):
            raise ValueError(
                "Revision model requires common binary visibility, without learned confidence weights"
            )
        if self.buffer.motion is not None:
            self.membership = self.buffer.motion[idx]
            self.summary["packet_motion"] = self.buffer.motion_stats.copy()
        return self.ii, self.jj, self.kk, self.targets, self.raw[None]

    def _measurements(self):
        if self.data_version == self.buffer.version:
            return
        if getattr(self.slam, "tracked_depth", None) is None:
            raise ValueError("Registered tracked depth required")
        td = self.slam.tracked_depth
        frames = self.jj.detach().cpu().numpy()
        xy = self.targets[0].detach().cpu().numpy()
        C = self.o.covariance_px2.detach().cpu().numpy()
        rho, p, valid = td.sample(frames, xy)
        p = np.minimum(p, td.max_precision)
        g = np.zeros_like(xy, dtype=float)
        extra = np.zeros(len(xy))
        unknown = np.zeros_like(xy, dtype=bool)
        for frame in np.unique(frames):
            ids = np.flatnonzero(frames == frame)
            g[ids], extra[ids], unknown[ids] = local_depth_geometry(
                *td._map(frame), xy[ids], C[ids], unknown_relative=self.edge_relative
            )
        make = lambda x: torch.as_tensor(
            x, device=self.targets.device, dtype=self.targets.dtype
        )
        self.rho = make(rho)
        self.precision = make(np.where(valid, p, 0))
        self.gradient = make(g)
        self.extra = make(extra)
        self.map_unknown_fraction = float(unknown[valid].mean()) if valid.any() else 0.0
        self.data_version = self.buffer.version

    def _visual_loss(self, res, dims):
        if not self.directional:
            cost, w = student_t_torch(res, dims, degrees_of_freedom=self.nu)
            return cost, w[:, None].expand_as(res)
        if __package__:
            from .directional_torch import separated
        else:
            from directional_torch import separated
        return separated(
            res, dims, self.nu, self.directional_mask, self.directional, self.axis_rule
        )

    def rows(self, poses, patches, intrinsics, r, Ji, Jj, Jz, valid):
        self._measurements()
        pred, Di, Dj, Dz, good = self.geometry(
            poses, patches, intrinsics, self.ii, self.jj, self.kk
        )
        pixel = (valid[0] > 0) & (self.raw > 0).all(-1)
        depth = pixel & good & (self.precision > 0) & (self.ii != self.jj)
        p = torch.where(depth, self.precision, torch.zeros_like(self.precision))
        M = conditional_whitener_torch(
            self.o.covariance_px2, self.gradient, p, self.extra
        )
        M = M * pixel[:, None, None]
        if self.directional:
            if __package__:
                from .directional_torch import rotate
            else:
                from directional_torch import rotate
            M, self.directional_mask = rotate(M, Jz, self.axis_control)
            self.directional_mask &= (self.jj - self.ii).abs() >= self.directional_min_age
        raw_r = torch.cat((r[0], (self.rho - pred)[:, None]), dim=1)
        raw_r = torch.where(pixel[:, None], raw_r, torch.zeros_like(raw_r))
        res = (M @ raw_r[:, :, None])[:, :, 0]
        matrices = []
        for P, D in [(Ji[0], Di), (Jj[0], Dj), (Jz[0], Dz)]:
            P = torch.where(pixel[:, None, None], P, torch.zeros_like(P))
            D = torch.where(depth[:, None], D, torch.zeros_like(D))
            matrices.append(M @ torch.cat((P, D[:, None, :]), dim=1))
        dims = pixel.to(torch.int64) * 2 + depth.to(torch.int64)
        cost, weight = self._visual_loss(res, dims)
        if self.membership is not None:
            cost = cost * self.membership
            weight = weight * self.membership[:, None]
        self.M = M
        self.pixel_support = pixel
        self.depth_support = depth
        self.dims = dims
        self.data_cost = float(cost.double().sum())
        self.summary.update(
            self.buffer.summary,
            pixel_factors=int(pixel.sum()),
            depth_factors=int(depth.sum()),
            depth_gradient_unknown_fraction=self.map_unknown_fraction,
        )
        return (
            res[None, :, :, None],
            *[J[None] for J in matrices],
            weight[None, :, :, None],
        )

    def birth(self, ids, rho, prior, precision):
        self.birth_ids = ids
        self.birth_prior = prior
        self.birth_precision = precision
        res = (prior - rho) * precision.clamp_min(0).sqrt()
        d = (precision > 0).to(torch.int64)
        _, w = student_t_torch(res[:, None], d, degrees_of_freedom=self.nu)
        return precision * w

    def bind_objective(
        self,
        poses,
        patches,
        intrinsics,
        fixedp,
        E,
        Q,
        w,
        *,
        bounds,
        project,
        pose_retract,
        depth_retract,
        block_matmul,
    ):
        self.candidate_checks = dict(
            evaluations=0, nonfinite=0, unprojectable_pixel=0, unprojectable_depth=0
        )
        self.bounds = bounds
        self.state = (poses, patches, intrinsics, int(fixedp), E, Q, w)
        self.project = project
        self.pose_retract = pose_retract
        self.depth_retract = depth_retract
        self.block_matmul = block_matmul

    def energy(self, alpha, dx):
        self.candidate_checks["evaluations"] += 1
        poses, patches, K, fixed, E, Q, w = self.state
        n = E.shape[1]
        dx = torch.as_tensor(dx, device=Q.device, dtype=Q.dtype).reshape(1, n, 1, 6, 1)
        dz = Q * (w - self.block_matmul(E.permute(0, 2, 1, 4, 3), dx).squeeze(dim=-1))
        candidate = self.pose_retract(
            poses,
            (alpha * dx).reshape(1, n, 6),
            fixed + torch.arange(n, device=Q.device),
        )
        x, y, rho = patches.unbind(dim=2)
        updated = self.depth_retract(
            rho, alpha * dz.reshape(1, -1, 1, 1), self.birth_ids
        ).clamp(min=1e-3, max=10.0)
        P = torch.stack((x, y, updated), dim=2)
        coords, valid = self.project(candidate, P, K, self.ii, self.jj, self.kk)
        mid = coords.shape[3] // 2
        if valid.ndim == 4:
            valid = valid[:, :, mid, mid]
        xy = coords[0, :, mid, mid, :]
        pred, _, _, _, good = self.geometry(candidate, P, K, self.ii, self.jj, self.kk)
        # Keep every selected observation in the cost even if its predicted
        # pixel moves out of the image. A hard image-boundary barrier across
        # thousands of tracks can freeze all shared pose/bias updates.
        for reason, reject in [
            ("nonfinite", not bool(torch.isfinite(xy[self.pixel_support]).all())),
            ("unprojectable_pixel", bool((~(valid[0] > 0) & self.pixel_support).any())),
            ("unprojectable_depth", bool((~good & self.depth_support).any())),
        ]:
            if reject:
                self.candidate_checks[reason] += 1
                return float("inf")
        r = torch.cat((self.targets[0] - xy, (self.rho - pred)[:, None]), dim=1)
        r = torch.where(self.pixel_support[:, None], r, torch.zeros_like(r))
        white = (self.M @ r[:, :, None])[:, :, 0]
        cost, _ = self._visual_loss(white, self.dims)
        center = P.shape[-1] // 2
        actual = P[0, self.birth_ids, 2, center, center]
        br = (self.birth_prior - actual) * self.birth_precision.clamp_min(0).sqrt()
        birth, _ = student_t_torch(
            br[:, None],
            (self.birth_precision > 0).to(torch.int64),
            degrees_of_freedom=self.nu,
        )
        if self.membership is not None:
            cost = cost * self.membership
        return float(cost.double().sum() + birth.double().sum())

    def visual_step(self, dx):
        before = self.energy(0.0, dx)
        alpha = 0.0
        after = before
        if not math.isfinite(before):
            raise FloatingPointError("Nonfinite current nonlinear visual cost")
        for i in range(self.backtracks):
            a = 2.0**-i
            cost = self.energy(a, dx)
            if math.isfinite(cost) and cost <= before + 1e-10 * max(1.0, abs(before)):
                alpha = a
                after = cost
                break
        self.record(alpha, before, after, gyro=False)
        return dx * alpha

    def record(self, alpha, before=None, after=None, *, gyro):
        self.step_alpha = float(alpha)
        self.steps += 1
        self.summary.update(
            steps=self.steps,
            step_alpha=float(alpha),
            gyro_active=bool(gyro),
            visual_cost_before=before,
            visual_cost_after=after,
            candidate_checks=dict(self.candidate_checks),
            objective_scope="Current frozen observation support; nonlinear projections/depth, joint Student-t, robust source depth",
            availability_prediction=int(self.slam.n),
        )
        if self.out:
            self.out.mkdir(parents=True, exist_ok=True)
            with (self.out / "joint_revision_iterations.jsonl").open("a") as f:
                f.write(json.dumps(self.summary, allow_nan=False) + "\n")
