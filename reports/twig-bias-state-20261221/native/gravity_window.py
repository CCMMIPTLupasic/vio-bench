"""Gravity observations that use only measurements up to the current exposure."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


def _unit(a):
    return a / max(np.linalg.norm(a), 1.e-10)


def cap(a, limit):
    return a * min(1., limit / max(np.linalg.norm(a), 1.e-10))


class ForceIntegral:
    """Hold world force between samples. Integrate force and its time integral."""

    def __init__(self, times, force):
        self.times = times
        self.force = force
        self.last = None
        self.previous = None
        self.impulse = np.zeros(3)
        self.second = np.zeros(3)

    def advance(self, t, rotation):
        times = self.times
        end = times.searchsorted(t, side="right")
        if self.previous is None:
            if end:
                self.last = rotation.apply(self.force[end - 1])
                dt = t - times[end - 1]
                self.impulse = self.last * dt
                self.second = self.impulse * (.5 * dt)
        else:
            t0, r0 = self.previous
            if t <= t0:
                raise ValueError("Non-increasing gravity clock")
            first = times.searchsorted(t0, side="right")
            if first and t - times[end - 1] > .05:
                raise ValueError("Stale accelerometer sample")
            if np.any(np.diff(times[max(first - 1, 0):end]) > .05):
                raise ValueError("Gap in accelerometer stream")
            self.second += self.impulse * (t - t0)
            if self.last is not None:
                dt = (times[first] if first < end else t) - t0
                self.impulse += self.last * dt
                self.second += self.last * dt * (t - t0 - .5 * dt)
            if first < end:
                s = times[first:end]
                w = (s - t0) / (t - t0)
                relative = (r0.inv() * rotation).as_rotvec()
                q = r0 * Rotation.from_rotvec(w[:, None] * relative)
                world = q.apply(self.force[first:end])
                dt = np.diff(np.append(s, t))
                self.impulse += np.einsum("i,ij->j", dt, world)
                self.second += np.einsum("i,ij->j", dt * (t - s - .5 * dt), world)
                self.last = world[-1]
        self.previous = (t, rotation)


@dataclass
class _Snapshot:
    time: float
    distance: float
    # Row 0 uses the post-graph frame, row 1 the integrated gyro frame.
    position: np.ndarray
    impulse: np.ndarray
    second: np.ndarray
    valid: bool


class _Chord:
    """Subtract visual velocity from the mean integrated force on a chord."""

    def __init__(self, span):
        self.span = span
        self.history = deque()

    def update(self, x):
        while len(self.history) > 1 and self.history[0].time < x.time - self.span:
            self.history.popleft()
        b = self.history[0] if self.history else x
        self.history.append(x)
        dt = max(.001, x.time - b.time)
        u = (x.second - b.second - x.position + b.position) / dt
        return x.time, b.time, u, b.valid, x.distance


class _Gravity:
    def __init__(self, span):
        self.span = span
        self.history = deque()

    def update(self, obs, frame):
        t, b, u, _, distance = obs
        self.history.append(obs)
        while self.history[0][0] < t - self.span:
            self.history.popleft()
        old, left, past, usable, start = self.history[0]
        dt = max(.001, t - old)
        dv = (u - past) / max(.001, .5 * (dt + b - left))
        mag = np.linalg.norm(dv, axis=1)
        valid = usable and dt >= self.span - .3 and np.all((6 < mag) & (mag < 14))
        speed = (distance - start) / dt
        return _unit(dv[0]), _unit(frame.inv().apply(dv[1])), valid, speed


class _Trend:
    """A local linear fit with a small slope penalty during warm-up."""

    def __init__(self):
        self.points = deque()
        self.moments = np.zeros(9)
        self.t0 = None

    def update(self, t, up, valid):
        if self.t0 is None:
            self.t0 = t
        u = t - self.t0
        while self.points and self.points[0][0] < t - 40.:
            self.moments -= self.points.popleft()[1]
        if valid:
            row = np.array([1., u, u*u, *up, *(u*up)])
            self.points.append((t, row))
            self.moments += row
        n = max(self.moments[0], 1.)
        m = self.moments[1] / n
        var = max(.01, self.moments[2] / n - m*m)
        level = self.moments[3:6] / n
        slope = (self.moments[6:] / n - level*m) / (var + .25)
        return _unit(level + slope * (u - m))


class GravityWindow:
    """Transport a velocity-compensated gravity observation to the latest frame.

    At low speed use an initial reference. At high speed suppress its slow
    trend and use the gyro to compensate for the delay of the long average.
    """

    def __init__(self, times, force, *, observer=False):
        self.observer = None
        if observer:
            from .tilt_observer import TiltObserver
            self.observer = TiltObserver()
        self.acc = ForceIntegral(times, force)
        self.short = _Chord(.8)
        self.long = _Chord(1.5)
        self.windows = [_Gravity(span) for span in (2., 5., 8.)]
        self.trend = _Trend()
        self.reference = np.zeros(3)
        self.previous = None
        self.delta = np.zeros(3)

    def advance(self, pose, gyro, valid=True):
        t, p = pose[0], pose[1:4]
        q = Rotation.from_quat(pose[4:])
        self.acc.advance(t, q)
        force = self.acc.impulse
        frame = Rotation.from_quat(gyro) * q.inv()
        first = self.previous is None
        if first:
            self.t0 = t
            self.position = p.copy()
            state = _Snapshot(t, 0., np.array([p, np.zeros(3)]),
                              np.array([force.copy(), np.zeros(3)]), np.zeros((2, 3)), False)
        else:
            prev, old_frame = self.previous
            dt = t - prev.time
            step = p - prev.position[0]
            mid = old_frame * Rotation.from_rotvec(.5 * (old_frame.inv() * frame).as_rotvec())
            dg = mid.apply(force - prev.impulse[0])
            dp = .5 * (old_frame.apply(step) + frame.apply(step))
            I = np.array([force.copy(), prev.impulse[1] + dg])
            J = prev.second + .5 * dt * (I + prev.impulse)
            state = _Snapshot(t, prev.distance + np.linalg.norm(step),
                              np.array([p, prev.position[1] + dp]), I, J, t >= self.acc.times[0])
        short, long = self.short.update(state), self.long.update(state)
        g, _, ready, speed = self.windows[0].update(short, frame)
        u, transported, ok, avg_speed = self.windows[1].update(long, frame)
        a, b, phase, _ = self.windows[2].update(long, frame)
        ref = self.trend.update(t, g, ready)
        change = np.zeros(3)
        if ok:
            blended = _unit(.75 * u + .25 * transported)
            self.reference += np.exp(-(t - self.t0) / 5.) * blended
            slow = cap(np.cross(blended, _unit(self.reference)), .05)
            change += slow / (1. + (avg_speed / 3.)**4)
        if self.observer is not None:
            change = self.observer.advance(state, q, frame, valid, self.acc, avg_speed, change)
        if ready:
            fast = np.cross(g, ref)
            if phase:
                fast += np.cross(b, a)
            ratio = (speed / 3.)**4
            change += cap(fast, .05) * ratio / (1. + ratio)
        if not first:
            self.position += Rotation.from_rotvec(.5 * (self.delta + change)).apply(step)
        self.previous = state, frame
        self.delta = change
        return np.r_[t, self.position, (Rotation.from_rotvec(change) * q).as_quat()]
