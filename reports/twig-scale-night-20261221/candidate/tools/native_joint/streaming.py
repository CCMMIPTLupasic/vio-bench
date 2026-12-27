"""Incremental post-graph estimator. Each output is immutable once published.

Input rows are IMU-to-world poses [seconds, metres xyz, quaternion xyzw].
The replay adapter supplies a timestamped IMU log, but each transition reads
only the measurements available up to its right endpoint.
"""
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from .joint_packet import JointStepper, PacketNoise
from .motion_bias import MotionBias, integrate


def _unit(x):
    return x / max(np.linalg.norm(x), 1.e-10)


class TiltStream:
    """Hold body force between samples and integrate once, in chronological order."""

    def __init__(self, stamps, force, speed_mps=2., span_s=5., reference_tau_s=None):
        if speed_mps <= 0 or span_s < 1:
            raise ValueError("Invalid tilt parameters")
        self.stamps, self.force = stamps, force
        if reference_tau_s is not None and (not np.isfinite(reference_tau_s) or reference_tau_s <= 0):
            raise ValueError("Expected a positive vertical reference time constant")
        self.reference_tau_s = reference_tau_s
        self.span, self.speed = span_s, speed_mps
        self.up_sum = np.zeros(3)
        self.impulse = np.zeros(3)
        self.previous = self.last_force = None
        self.history = deque()
        self.index = -1
        self.travel = 0.
        self.delta = np.zeros(3)

    def advance(self, pose):
        t, p = pose[0], pose[1:4]
        s = self.stamps
        end = s.searchsorted(t, side="right")
        if self.previous is None:
            self.reference_start = t
            self.pos = p.copy()
            if end:
                self.last_force = Rotation.from_quat(pose[4:]).apply(self.force[end-1])
                self.impulse += self.last_force * (t-s[end-1])
            velocity = np.zeros(3)
            b = (0, t, p, self.impulse)
        else:
            prev = self.previous
            if t <= prev[0]:
                raise ValueError("Non-increasing tilt clock")
            step = p-prev[1:4]
            self.travel += np.linalg.norm(step)
            first = s.searchsorted(prev[0], side="right")
            if first and t-s[end-1] > .05:
                raise ValueError("Stale accelerometer sample")
            if first:
                until = t if first == end else s[first]
                self.impulse += self.last_force * (until-prev[0])
            if end > first:
                if np.any(np.diff(s[max(0, first-1):end]) > .05):
                    raise ValueError("Gap in accelerometer stream")
                a = (s[first:end]-prev[0])/(t-prev[0])
                r0, r1 = Rotation.from_quat([prev[4:], pose[4:]])
                r = r0*Rotation.from_rotvec(a[:, None]*(r0.inv()*r1).as_rotvec())
                world = r.apply(self.force[first:end])
                self.impulse += np.diff(np.r_[s[first:end], t]) @ world
                self.last_force = world[-1]
            b = next((row for row in self.history if row[1] >= t-.5), self.history[-1])
            velocity = (p-b[2])/max(.001, t-b[1])
        self.index += 1
        corrected = (self.impulse+b[3])*.5-velocity
        self.history.append((self.index, t, p.copy(), self.impulse.copy(), corrected,
                             b[0] > 0 and b[1] >= s[0], self.travel))
        while self.history[0][1] < t-self.span:
            self.history.popleft()
        i = self.history[0]
        dt = t-i[1]
        up = corrected-i[4]
        magnitude = np.linalg.norm(up)/max(.001, dt)
        change = np.zeros(3)
        if dt >= self.span-.3 and i[5] and 6 < magnitude < 14:
            # Decay the weight of later observations in the reference only.
            # The current local vertical continues to use a sliding window.
            w = (1. if self.reference_tau_s is None else
                 np.exp(-(t - self.reference_start) / self.reference_tau_s))
            self.up_sum += w * _unit(up)
            change = np.cross(_unit(up), _unit(self.up_sum))
            speed = (self.travel-i[6])/dt
            change *= min(.05/max(np.linalg.norm(change), 1.e-9), 1.)/(1+(speed/self.speed)**4)
        if self.previous is not None:
            self.pos += Rotation.from_rotvec(.5*(self.delta+change)).apply(step)
        self.previous, self.delta = pose.copy(), change
        r = Rotation.from_rotvec(change)*Rotation.from_quat(pose[4:])
        return np.r_[t, self.pos, r.as_quat()]


def _mid(r, q):
    return r * Rotation.from_rotvec(.5*(r.inv()*q).as_rotvec())


class CourseStream:
    """Convert each new gyro interval into a local rotation and a heading update."""

    def __init__(self, T, K, stamps, omega, warmup=20, update=10):
        self.stamps, self.omega = stamps, omega
        self.T = T
        self.model = MotionBias(T, K, warmup, update)
        self.width = None
        self.samples = []
        self.corrected = self.raw = Rotation.identity()
        self.previous = self.out = self.anchor = None
        self.bias = self.old_bias = np.zeros(3)
        self.changed_at = -np.inf
        self.count = 0
        self.turn = None

    def _interval(self, t0, t):
        s = self.stamps
        a, b = s.searchsorted([t0, t], side="right")
        if a == 0:
            return (Rotation.identity(),)*3
        sl = slice(a-1, b)
        rates = self.omega[sl]
        times = s[sl]
        clock = np.array([t0, t])
        raw = integrate(clock, times, rates)[-1]
        if self.anchor is None:
            return raw, raw, raw
        bias = np.where((times < self.changed_at)[:, None], self.old_bias, self.bias)
        packet = integrate(clock, times, rates-bias)[-1]
        heading = packet
        # The heading anchor also corrects the left sample at first activation.
        # The packet model changes bias only on new IMU samples.
        if self.count == 1 and t0 == self.changed_at and times[0] < t0:
            heading = integrate(clock, times, rates-self.bias)[-1]
        return raw, packet, heading

    def _observe(self, native, image):
        self.samples.append((native.copy(), self.raw.as_quat(), image))
        if self.width is None and len(self.samples) >= 11:
            self.width = next((k for k in (10, 8, 6, 4, 2)
                               if self.samples[k][0][0]-self.samples[0][0][0] < 1.6), 0)
        if self.width == 0:
            self.samples.clear()
        bias = None
        while self.width and len(self.samples) > self.width:
            block = self.samples[:self.width+1]
            del self.samples[:self.width]
            poses, raw, images = zip(*block)
            value = self.model.observe(np.array(poses), Rotation.from_quat(raw),
                                       images.__getitem__)
            if value is not None:
                bias = value
        return bias

    def advance(self, native, projected, image):
        t = native[0]
        if projected[0] != t or not np.isfinite([native, projected]).all():
            raise ValueError("Expected synchronized finite projections")
        valid = t >= self.stamps[0]
        result = projected.copy()
        if self.previous is not None:
            t0 = self.previous[0]
            if t <= t0:
                raise ValueError("Non-increasing camera clock")
            raw, corrected, heading = self._interval(t0, t)
            self.raw = self.raw * raw
            self.corrected = self.corrected * corrected
            if self.anchor is not None:
                if self.turn is not None:
                    heading = self.turn.correct(self.anchor, heading, self.up, self.T[:3, 2])
                self.anchor = self.anchor * heading
                r0, r1 = Rotation.from_quat([self.previous[4:], projected[4:]])
                fwd = self.T[:3, 2]
                a, b = r1.apply(fwd), self.anchor.apply(fwd)
                a -= (a @ self.up)*self.up
                b -= (b @ self.up)*self.up
                if min(np.linalg.norm(a), np.linalg.norm(b)) <= .4:
                    raise ValueError("Heading ill-defined near vertical viewing direction")
                yaw = np.arctan2(np.cross(a, b) @ self.up, a @ b)
                h = Rotation.from_rotvec(yaw*self.up)*r1
                step = _mid(r0, r1).inv().apply(projected[1:4]-self.previous[1:4])
                result[1:4] = self.out[1:4]+_mid(Rotation.from_quat(self.out[4:]), h).apply(step)
                result[4:] = h.as_quat()
        if valid and self.turn is not None:
            self.turn.observe(native, self.raw)
        bias = self._observe(native, image) if valid else None
        if bias is not None:
            if self.turn is not None:
                self.turn.update()
            self.old_bias, self.bias = self.bias, bias
            self.changed_at = t
            if self.anchor is None:
                self.anchor = Rotation.from_quat(projected[4:])
                self.up = self.anchor.apply(-self.T[:3, 1])
            self.count += 1
        self.previous, self.out = projected.copy(), result.copy()
        return result, self.corrected, valid


@dataclass(frozen=True)
class StreamTuning:
    bias_warmup: int = 20
    tilt_speed_mps: float = 2.
    preferred_tracks: int = 0
    reference_tau_s: Optional[float] = None
    propagate_scale: bool = False
    gyro_tilt: bool = False
    turn_gain: bool = False
    ray_power: float = 0.
    confirm_turn: bool = False
    velocity_window: bool = False
    tilt_observer: bool = False
    scale_continuity: bool = False


class PoseStream:
    """Accept each consecutive projected frame once. Return zero, one or two poses."""

    def __init__(self, T, K, stamps, rates, force, noise=None, *, tuning=StreamTuning()):
        self.course = CourseStream(T, K, stamps, rates, warmup=tuning.bias_warmup)
        self.turn_check = None
        if tuning.confirm_turn:
            if not tuning.turn_gain:
                raise ValueError("Turn confirmation requires turn gain")
            from .turn_check import CheckedTurn
            self.turn_check = self.course.turn = CheckedTurn(T[:3, :3], K)
        elif tuning.turn_gain:
            from .turn_gain import TurnGain
            self.course.turn = TurnGain(T[:3, :3])
        self.tilt = TiltStream(stamps, force, speed_mps=tuning.tilt_speed_mps,
                               reference_tau_s=tuning.reference_tau_s)
        self.T, self.K = T, K
        self.noise = noise or PacketNoise(anchor_distance=5., cross_track_px=1.2,
                                          preferred_tracks=tuning.preferred_tracks,
                                          ray_power=tuning.ray_power)
        self.queue = []
        self.gyro_tilt = None
        if tuning.gyro_tilt:
            from .gyro_tilt import GyroTilt
            self.gyro_tilt = GyroTilt(speed_mps=tuning.tilt_speed_mps)
        self.window = None
        self.scale_continuity = tuning.scale_continuity
        if self.scale_continuity and not tuning.velocity_window:
            raise ValueError("Scale continuity requires velocity window")
        if tuning.tilt_observer and not tuning.velocity_window:
            raise ValueError("Tilt observer requires velocity window")
        if tuning.velocity_window:
            if self.gyro_tilt is None:
                raise ValueError("Velocity window requires gyro tilt")
            from .velocity_window import VelocityWindow
            self.window = VelocityWindow(stamps, force, observer=tuning.tilt_observer)
        self.joint = None
        self.closed = False
        self.stereo_guard = None
        self.turn_consensus = None

    def enable_turn_consensus(self):
        """Enable only on a fresh Observer stream."""
        from .turn_consensus import TurnConsensus
        if self.joint is not None or self.window is None or self.closed:
            raise RuntimeError("Enable before the first frame with the velocity window active")
        if self.stereo_guard is None:
            raise RuntimeError("Enable stereo guard before turn consensus")
        self.turn_consensus = TurnConsensus()
        self.stereo_guard.turns = self.turn_consensus.turns

    def enable_stereo_guard(self, fb, *, limit=.20, band=.30, threshold=.005,
                            require_motion=False):
        """Call before the first frame. fb in px*m, after stereo calibration."""
        from .metric_stereo import StereoGuard
        if self.joint is not None or self.window is None or self.closed:
            raise RuntimeError("Enable before the first frame with the velocity window active")
        if self.turn_consensus is not None:
            raise RuntimeError("Cannot replace the stereo guard during turn consensus")
        guard = StereoGuard(fb, limit=limit, band=band)
        self.window.enable_acceleration_gate(threshold)
        self.window.require_motion = bool(require_motion)
        self.stereo_guard = guard

    def _publish(self, row, gyro, covered):
        if self.gyro_tilt is not None:
            row = self.gyro_tilt.advance(row, gyro, covered, self.tilt.impulse)
        return self.tilt.advance(row)

    def _window_row(self, row, gyro, valid, gain=1., *, evidence=None, flush=False):
        post = self.gyro_tilt.advance(row, gyro, valid, self.window.impulse)
        if self.turn_consensus is not None:
            post = self.turn_consensus.advance(post, valid, self.window.impulse)
        return self.window.advance(post, gyro, valid, gain, self.joint.covariance,
                                   evidence=evidence, flush=flush)

    def push(self, native, projected, image, observe):
        if self.closed:
            raise ValueError("Stream closed")
        pose, gyro, covered = self.course.advance(native, projected, image)
        if self.turn_consensus is not None:
            self.turn_consensus.push(native)
        self.queue.append((pose, gyro.as_quat(), covered))
        if self.joint is None:
            if self.turn_check is not None:
                self.turn_check.packet(native, self.course.raw, None)
            self.joint = JointStepper(self.K, self.T, self.noise, pose,
                                      keep_covariance=self.window is not None)
            if self.window is not None:
                if self.scale_continuity:
                    self.scale_origin = native[1:4].copy(), pose[1:4].copy()
                return self._window_row(pose, self.queue[0][1], covered)
            return [self._publish(pose, self.queue[0][1], covered)]
        if len(self.queue) < 3:
            return []
        poses, gyros, covered = zip(*self.queue)
        points = observe() if all(covered) else None
        if self.turn_check is not None:
            self.turn_check.packet(native, self.course.raw, points)
        if self.stereo_guard is not None:
            self.window.stereo_cue = self.stereo_guard.update(
                points, [pose[0] for pose in poses], self.course.stamps,
                self.course.omega, self.T, self.K)
        rows, stats = self.joint.step(np.array(poses), Rotation.from_quat(gyros), points)
        del self.queue[:2]
        if self.window is not None:
            evidence = None
            if self.scale_continuity:
                from .velocity_window import ScaleEvidence
                graph, corrected = self.scale_origin
                evidence = ScaleEvidence.measure(
                    stats[1], np.linalg.norm(native[1:4] - graph),
                    np.linalg.norm(rows[-1, 1:4] - corrected), self.joint.covariance)
                self.scale_origin = native[1:4].copy(), rows[-1, 1:4].copy()
            result = []
            for row, g, ok in zip(rows, gyros[1:], covered[1:]):
                result.extend(self._window_row(row, g, ok, stats[1], evidence=evidence))
            return result
        return [self._publish(row, g, ok) for row, g, ok in zip(rows, gyros[1:], covered[1:])]

    def flush(self):
        """One unpaired final frame receives the last offset, without a new fit."""
        if self.closed:
            return []
        self.closed = True
        if len(self.queue) != 2:
            return []
        last = self.queue[1][0].copy()
        last[1:4] += self.joint.position-self.queue[0][0][1:4]
        if self.window is not None:
            return self._window_row(last, self.queue[1][1], self.queue[1][2], flush=True)
        return [self._publish(last, self.queue[1][1], self.queue[1][2])]
