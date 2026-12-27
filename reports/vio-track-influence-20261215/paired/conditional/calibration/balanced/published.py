"""Standalone snapshot of the online estimator for numerical checks."""
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation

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


class Anchor:
    """Map new graph poses into the corrected frame without revising old outputs."""

    def __init__(self):
        self.rotation, self.offset = Rotation.identity(), np.zeros(3)
        self.time = -np.inf
        self.scale = None

    def update(self, original, corrected):
        if original[0] != corrected[0] or original[0] <= self.time:
            raise ValueError("Expected matched, increasing anchor timestamps")
        if self.scale is not None:
            self.scale.update(original[0], original[1:4], corrected[1:4])
        self.time = original[0]
        self.rotation = Rotation.from_quat(corrected[4:])*Rotation.from_quat(original[4:]).inv()
        self.offset = corrected[1:4]-self.rotation.apply(original[1:4])

    def apply(self, rows):
        if not len(rows):
            return rows
        if rows[0, 0] < self.time:
            raise ValueError("Cannot propagate a future anchor into the past")
        out = rows.copy()
        out[:, 1:4] = self.rotation.apply(rows[:, 1:4])+self.offset
        out[:, 4:] = (self.rotation*Rotation.from_quat(rows[:, 4:])).as_quat()
        return out if self.scale is None else self.scale.apply(out)


class HorizonScale:
    """Transport only the displacement since the most recent settled pose."""

    def __init__(self, span_s=1.0, prior_m=0.5, reference_m=1.0, clip=0.12):
        if not (
            np.isfinite([span_s, prior_m, reference_m, clip]).all()
            and min(span_s, prior_m, reference_m, clip) > 0
        ):
            raise ValueError("Invalid scale window")
        self.span = span_s
        self.prior = prior_m
        self.reference = reference_m
        self.clip = clip
        self.window = deque()
        self.factor = 1.0

    def update(self, t, native, corrected):
        a, b = np.asarray(native, float), np.asarray(corrected, float)
        if a.shape != (3,) or b.shape != (3,) or not np.isfinite(np.r_[t, a, b]).all():
            raise ValueError("Need a timestamp and two finite positions")
        if self.window and t <= self.window[-1][0]:
            raise ValueError("Expected strictly increasing timestamps")
        if self.window and t - self.window[-1][0] > self.span:
            self.window.clear()
        self.window.append((t, a.copy(), b.copy()))
        while len(self.window) > 1 and self.window[1][0] <= t - self.span:
            self.window.popleft()
        if len(self.window) < 2:
            self.factor = 1.0
            return self.factor
        q = np.array([v[1:] for v in self.window])
        u, v = np.linalg.norm(np.diff(q, axis=0), axis=-1).T
        w = np.minimum(
            1.0, self.clip / np.maximum(np.abs(v / np.maximum(u, 1.0e-8) - 1.0), 1.0e-6)
        )
        w[u < 1.0e-6] = 0.0
        gain = (w @ v + self.prior) / (w @ u + self.prior)
        distance = np.linalg.norm(a - self.window[0][1])
        confidence = 1.0 / (1.0 + (self.reference / max(distance, 1.0e-6)) ** 4)
        self.factor = 1.0 + confidence * (gain - 1.0)
        return self.factor

    def apply(self, output):
        if not len(output) or not self.window:
            return output
        t, _, c = self.window[-1]
        if output[0, 0] < t:
            raise ValueError("Future anchor")
        p = output.copy()
        p[:, 1:4] = c + self.factor * (p[:, 1:4] - c)
        return p
