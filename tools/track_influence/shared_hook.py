"""One CT3 / SuperPoint / stereo stream, two local graph states and an IMU step combiner."""

import copy
import dataclasses
import os
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .conditional_step import reliability


class Integrator:
    """Combine ordered body poses without using future estimates or ground truth."""

    def __init__(self, reference="start"):
        if reference not in ("start", "end"):
            raise ValueError("Reference must be start or end")
        self.reference = reference
        self.previous_a = self.previous_b = self.pos = None

    def push(self, a, b):
        if (
            a.shape != (8,)
            or b.shape != (8,)
            or not np.isfinite([a, b]).all()
            or a[0] != b[0]
        ):
            raise ValueError("Two finite TUM poses with a common clock required")
        out = a.copy()
        if self.previous_a is None:
            self.pos = a[1:4].copy()
        else:
            if a[0] <= self.previous_a[0]:
                raise ValueError("Non-monotone output clock")
            # With an endpoint reference both orientations already exist
            # when the displacement arrives, even after a stalled interval.
            u, v = (
                (a, b)
                if self.reference == "end"
                else (self.previous_a, self.previous_b)
            )
            R = Rotation.from_quat(u[4:]) * Rotation.from_quat(v[4:]).inv()
            self.pos += R.apply(b[1:4] - self.previous_b[1:4])
        self.previous_a, self.previous_b = a.copy(), b.copy()
        out[1:4] = self.pos
        return out


def validate_weights(power, cutoff):
    if not np.isfinite(power) or power <= 0:
        raise ValueError("Reliability exponent must be positive and finite")
    if cutoff is not None and (power != 1 or not 0 <= cutoff <= 1):
        raise ValueError("Choose either a power or a cutoff in [0,1]")


def weight_track(q, *, power=1, cutoff=None):
    """Pure transform. A track with no prior revisions retains weight one."""
    validate_weights(power, cutoff)
    if cutoff is not None:
        return (q >= cutoff).to(q.dtype)
    return q if power == 1 else q.pow(power)


def graph_pair(slam, mode, folder, power, cutoff, floor):
    from tools.native_joint.sparse_frontend import measurements

    main = slam.joint_revision_model
    other = copy.copy(main)
    other._measurements = MethodType(measurements, other)
    other.out = None
    other.summary = main.summary.copy()
    primary = slam.gyro_bias_ba
    secondary = copy.copy(primary)
    secondary.summary = primary.summary.copy()
    secondary.bias = primary.bias.copy()
    secondary.out = folder / "gyro2"
    secondary.out.mkdir()
    assert primary.mode == "estimate" and not slam.gyro_prior
    # Raw packet cache, calibrated depth, motion membership and IMU preintegration
    # are data-only. Pose/depth iterates, line search and gyro bias are separate.
    select_a, select_b = main.select, other.select

    def select_main(*args, **kw):
        answer = select_a(*args, **kw)
        C = main.o.covariance_px2
        main.o = dataclasses.replace(
            main.o,
            covariance_px2=torch.eye(2, dtype=C.dtype, device=C.device).expand_as(C),
        )
        return answer

    def select_other(*args, **kw):
        answer = select_b(*args, **kw)
        if mode == "shared":
            ids, inv = torch.unique(other.kk, return_inverse=True, sorted=True)
            q = reliability(other, other.o.covariance_px2, ids, inv)
            other.membership = other.membership * weight_track(
                q, power=power, cutoff=cutoff
            )
        return answer

    main.select, other.select = select_main, select_other
    if mode in ("geometry", "mass", "sparse"):
        from .geometry_gate import attach_geometry

        main.geometry_trace = []
        attach_geometry(
            other, mode, reliability, main.geometry_trace, floor=floor, cutoff=cutoff
        )
    main.summary["ablation"] = mode
    init, update = slam.init_motion, slam.update
    module = update.__func__.__globals__
    SE3 = module["SE3"]
    x = SimpleNamespace(
        poses=slam.poses_.clone(), patches=slam.patches_.clone(), count=0
    )
    slam.second_solution = x

    def both_init():
        init()
        n = slam.n
        x.patches[n] = slam.patches_[n]
        if slam.is_initialized:
            empty = slam.dprior_[n * slam.M : (n + 1) * slam.M] <= 0
            x.patches[n, empty, 2] = torch.median(x.patches[n - 3 : n, :, 2])
        original = slam.poses_
        try:
            slam.poses_ = x.poses
            init()
        finally:
            slam.poses_ = original

    def both_update():
        update()
        n = slam.n
        steps = module["budget"](
            n, slam.cfg.slam.num_init, slam.kf_stride, slam.cfg.slam.ITER, 0
        )
        if not steps:
            return
        G = SE3(x.poses.view(1, slam.N, 7))
        patches = x.patches.view(1, slam.N * slam.M, 3, slam.P, slam.P)
        try:
            slam.joint_revision_model, slam.gyro_bias_ba = other, secondary
            for _ in range(steps):
                G, patches = module["BA"](
                    G,
                    patches,
                    slam.intrinsics.detach(),
                    slam.targets.detach(),
                    slam.weights.detach(),
                    1.0e-4,
                    slam.ii,
                    slam.jj,
                    slam.kk,
                    [0, 0, slam.wd, slam.ht],
                    ep=10,
                    fixedp=max(1, n - slam.cfg.slam.OPTIMIZATION_WINDOW),
                    structure_only=False,
                    loss=slam.cfg.slam.LOSS,
                )
                x.count += 1
                if other.step_alpha == 0.0:
                    break
            x.poses[:] = G.vec().reshape(slam.N, 7)
            x.patches[:] = patches.reshape_as(x.patches)
        finally:
            slam.joint_revision_model, slam.gyro_bias_ba = main, primary

    slam.init_motion, slam.update = both_init, both_update


def attach_pair(cb, folder, reference):
    from tools.native_joint.anchor_stream import Anchor
    from tools.native_joint.live_packets import LivePackets
    from tools.native_joint.streaming import StreamTuning

    a = cb.consumer
    assert cb.anchor_lag and a.preview is None
    course = a.stream.course
    # Use a second CPU state machine, running synchronously in the first
    # consumer's FIFO worker. Each observation packet is computed just once.
    tuning = StreamTuning(**cb._tuning)
    b = LivePackets(
        folder / "pooled.txt",
        a.T,
        a.K,
        course.stamps,
        course.omega,
        a.stream.tilt.force,
        a.sample_maps,
        tuning=tuning,
    )
    b.anchor = Anchor()
    cache = {}
    capture = SimpleNamespace()
    capture.submit = lambda k, frame, packet, start, poses, current: cache.__setitem__(
        k, (poses, current)
    )
    capture.close = lambda k: None
    process = a._process
    emit = a._emit
    emit_b = b._emit
    combiner = Integrator(reference)
    base_file = (folder / "groups.txt").open("x")
    holder = []

    def on_b(rows, k):
        if len(rows):
            assert not holder
            holder.append((k, rows))
        return emit_b(rows, k)

    def on_a(rows, k):
        if not len(rows):
            return emit(rows, k)
        trigger, alt = holder.pop()
        assert trigger == k and len(rows) == len(alt)
        out = []
        for u, v in zip(rows, alt):
            base_file.write(
                " ".join(f"{item:.17g}" for item in u) + " " + str(k) + "\n"
            )
            out.append(combiner.push(u, v))
        return emit(np.array(out), k)

    def both(k, frame, packet, start, poses, current):
        y, now = cache.pop(k)
        if k - 2 in a.observations:
            b.observations[k - 2] = a.observations[k - 2]
        b._process(k, frame, packet, start, y, now)
        process(k, frame, packet, start, poses, current)
        assert not holder

    a._process, a._emit, b._emit = both, on_a, on_b

    def finish(k):
        assert not cache and not holder
        base_file.close()
        stats = b.close(k)
        assert stats["emitted"] == a.emitted
        return stats

    cb._secondary, cb._finish = capture, finish


def install(mode="shared", reference="start", *, power=1, cutoff=None, floor=None):
    """Register both solutions in a fresh December Balanced worker.

    sharedpixel disables track-level pooling in the second solution.
    geometry, sparse and mass adapt between cutoff (default .85) and linear q
    using a relative floor (default .90). Other modes remain unchanged.
    """
    if mode in ("geometry", "mass", "sparse"):
        floor = 0.90 if floor is None else floor
        cutoff = 0.85 if cutoff is None else cutoff
        if not 0 < floor < 1:
            raise ValueError("Information floor must be between zero and one")
    elif floor is not None:
        raise ValueError("Only adaptive modes accept a floor")
    validate_weights(power, cutoff)
    if mode == "sharedpixel" and (power != 1 or cutoff is not None):
        raise ValueError("Track weights are disabled in sharedpixel")
    if getattr(install, "installed", False):
        raise RuntimeError("Start a fresh process for another variant")
    from tools.native_joint import live_packets, online_runtime, sparse_frontend

    if mode not in (
        "shared",
        "sharedpixel",
        "geometry",
        "mass",
        "sparse",
    ) or reference not in (
        "start",
        "end",
    ):
        raise ValueError("Unsupported dual-solution configuration")
    folder = Path(os.environ["ONLINE_TMP"])
    original = sparse_frontend.install
    advance = live_packets.LiveCallback.advance
    init = online_runtime.Session.__init__

    def start(self, *args, **kw):
        init(self, *args, **kw)
        self.callback._tuning = self.parameters["stream_tuning"]

    def prepare(slam):
        original(slam)
        graph_pair(slam, mode, folder, power, cutoff, floor)
        print("INSTALLED", mode, flush=True)

    def step(self, k, slam, image, rho, precision, T_rect_imu, SE3, last):
        if not hasattr(self, "_secondary"):
            attach_pair(self, folder, reference)
        temp = copy.copy(self)
        temp.consumer = self._secondary
        view = SimpleNamespace(
            poses_=slam.second_solution.poses,
            n=slam.n,
            kf_stride=slam.kf_stride,
            tlist=slam.tlist,
            is_initialized=slam.is_initialized,
        )
        advance(temp, k, view, image, rho, precision, T_rect_imu, SE3, last)
        result = advance(self, k, slam, image, rho, precision, T_rect_imu, SE3, last)
        if last:
            st = self._finish(k)
            slam.joint_revision_model.summary["shared"] = {
                "reference": reference,
                "power": power,
                "cutoff": cutoff,
                "secondary": st,
                "steps": slam.second_solution.count,
            }
            if mode in ("geometry", "mass", "sparse"):
                model = slam.joint_revision_model
                model.summary["shared"].update(floor=floor, trace=model.geometry_trace)
        return result

    sparse_frontend.install = prepare
    live_packets.LiveCallback.advance = step
    online_runtime.Session.__init__ = start
    install.installed = True
