"""Isolated hook for the Balanced online adapter, no second tracking pass."""

import copy
import dataclasses
import inspect

import numpy as np
import torch

from .conditional_step import HeadCorrection, normal_blocks, reliability, solve


def linearize(slam, SE3, mode):
    from tools.native_joint.sparse_frontend import measurements

    model = slam.joint_revision_model
    # Canonical row selection and all measurements are from the most recent BA call.
    # Removal of old factors after BA must not be used to index the retained tensors.
    n = slam.n
    fixed = model.state[3]
    assert n > fixed and int(model.jj.max()) == n - 1 and int(model.ii.max()) < n
    poses = SE3(slam.poses)
    patches = slam.patches
    K = slam.intrinsics
    pops = inspect.getclosurevars(model.project).nonlocals["pops"]
    coords, v, jac = pops.transform(
        poses, patches, K, model.ii, model.jj, model.kk, jacobian=True
    )
    mid = coords.shape[3] // 2
    c = coords[:, :, mid, mid, :]
    r = model.targets - c
    lo, bot, hi, top = model.bounds
    ok = (
        (r.norm(dim=-1) < 250)
        & (c[..., 0] > lo)
        & (c[..., 0] < hi)
        & (c[..., 1] > bot)
        & (c[..., 1] < top)
    )
    v = v * ok.float()
    r = r * v[..., None]
    ids, inv = torch.unique(model.kk, sorted=True, return_inverse=True)
    assert torch.equal(ids, model.birth_ids)
    d = patches[0, ids, 2, mid, mid]
    # The branch uses its own weights and geometry. No calls to the bias solver.
    branch = copy.copy(model)
    branch.summary = {}
    branch._measurements = lambda: measurements(branch)
    birth = branch.birth(ids, d, model.birth_prior, model.birth_precision)

    cov = model._spread
    if mode == "unit-schur":
        branch.data_version = branch.buffer.version
    else:
        branch.o = dataclasses.replace(model.o, covariance_px2=cov)
        branch.data_version = -1
    rows = branch.rows(poses, patches, K, r, *jac, v)
    if mode == "pooled-schur":
        trust = reliability(model, cov, ids, inv)
        rows = (*rows[:-1], rows[-1] * trust[None, :, None, None])
    blocks = normal_blocks(
        rows,
        model.ii - fixed,
        model.jj - fixed,
        inv,
        n - fixed,
        len(ids),
        birth,
        model.birth_prior - d,
    )
    matrices = {mode: blocks["schur"]}
    R = (
        SE3(slam.poses_[fixed:n])
        .inv()
        .matrix()
        .detach()
        .cpu()
        .numpy()[:, :3, :3]
        .astype(float)
    )
    return solve(matrices, R)


def install(mode="bounded"):
    """Install once before session construction in the December Balanced runtime.

    Use a separate process for each variant. Nothing is patched on import.
    The main BA keeps motion membership and disables revision covariance.
    """
    if mode not in ("bounded", "boundedunit", "boundedpixel"):
        raise ValueError("Unknown conditional step")
    if getattr(install, "installed", False):
        raise RuntimeError("Start a fresh process for another variant")
    option = {
        "bounded": "pooled-schur",
        "boundedunit": "unit-schur",
        "boundedpixel": "pixel-schur",
    }[mode]
    from tools.native_joint import live_packets, sparse_frontend

    original = sparse_frontend.install
    advance = live_packets.LiveCallback.advance

    def init(slam):
        original(slam)
        model = slam.joint_revision_model
        assert model.packet_motion and model.sigma == 1
        select = model.select

        def select_base(*args, **kwargs):
            result = select(*args, **kwargs)
            model._spread = model.o.covariance_px2
            C = torch.eye(2, device=model._spread.device, dtype=model._spread.dtype)
            model.o = dataclasses.replace(
                model.o, covariance_px2=C.expand_as(model._spread)
            )
            return result

        model.select = select_base
        model.summary["ablation"] = mode
        print("INSTALLED", mode, flush=True)

    def step(self, k, slam, image, rho, precision, T_rect_imu, SE3, last):
        consumer = self.consumer
        if not hasattr(self, "conditional_pending"):
            self.conditional_pending = {}
            self.published = 0
            self.adjust = HeadCorrection()

            self.windows = []
            self.counter = 0
            emit = consumer._emit

            def output(rows, available):
                if not len(rows):
                    return emit(rows, available)
                first, shift = self.conditional_pending.pop(available)
                assert (
                    first + len(rows) == available + 1 and consumer.anchor is not None
                )
                rows = np.array(rows, copy=True)
                if (
                    len(rows) == 1
                    and getattr(self, "last_position_shift", None) is not None
                    and available % 2
                ):
                    world = self.last_position_shift[None]
                else:
                    world = consumer.anchor.rotation.apply(shift)
                self.last_position_shift = world[-1].copy()
                rows[:, 1:4] += world
                self.published += len(rows)
                return emit(rows, available)

            consumer._emit = output
        first = self.head
        while first <= k and slam.tlist[first] < self.start_time:
            first += 1
        if slam.is_initialized and first <= k and (last or k % 2 == 0):
            if k % 2 == 0:
                with torch.no_grad():
                    delta = linearize(slam, SE3, option)[option]
                self.windows.append(len(delta))
                self.counter += 1
                shift = self.adjust.step(
                    delta, k + 1, first, k, slam.S_slam - slam.kf_stride
                )
            else:
                shift = np.zeros((1, 3))

            self.conditional_pending[k] = (first, shift)
        stats = advance(self, k, slam, image, rho, precision, T_rect_imu, SE3, last)
        if last:
            assert not self.conditional_pending and self.published == stats["emitted"]
            model = slam.joint_revision_model
            model.summary["conditional"] = {
                "steps": self.counter,
                "window_min": min(self.windows),
                "window_max": max(self.windows),
                "outputs": self.published,
            }
        return stats

    sparse_frontend.install = init
    live_packets.LiveCallback.advance = step
    install.installed = True
