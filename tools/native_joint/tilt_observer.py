"""Experimental error-state observer for the low-frequency gravity correction.

The filter state is [tilt in world axes, residual body gyro bias, residual
body accelerometer bias]. Only the tilt perpendicular to gravity is applied.
Bias estimates never replace the independent heading calibration.
"""
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from .gravity_window import _Chord, _Gravity, _unit, cap


def _mul(a, b):
    return np.einsum("ij,jk->ik", a, b)


def _mv(a, b):
    return np.einsum("ij,j->i", a, b)


def _skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


class TiltObserver:
    """Transport a 6.5 s force average using the gyro, with 0.5 s chords."""

    span = 6.5
    chord = .5

    def __init__(self):
        self.velocity = _Chord(self.chord)
        self.gravity = _Gravity(self.span)
        self.reference = np.zeros(3)
        self.previous = None
        self.integral = np.zeros((3, 3))
        self.second = np.zeros((3, 3))
        self.short = deque()
        self.long = deque()
        self.x = np.zeros(9)
        self.P = np.diag(np.repeat([.01**2, .002**2, .005**2], 3))
        self.vibration = deque()
        self.change_sum = 0.
        self.weight = 0.

    def _mean_rotation(self, t, dt, gyro, frame):
        # Use the same averaging kernel as the gravity measurement for a
        # constant bias. A body offset rotates as the robot turns.
        now = gyro.as_matrix()
        if self.previous is not None:
            inc = .5 * dt * (now + self.previous[3])
            self.second += dt * (self.integral + .5 * inc)
            self.integral += inc
        while len(self.short) > 1 and self.short[0][0] < t - self.chord:
            self.short.popleft()
        if self.short:
            left, value = self.short[0]
            m = (self.second - value) / max(.001, t - left)
        else:
            left, m = t, np.zeros((3, 3))
        self.short.append((t, self.second.copy()))
        self.long.append((t, left, m))
        while self.long[0][0] < t - self.span:
            self.long.popleft()
        old, past, u = self.long[0]
        duration = .5 * ((t - old) + (left - past))
        return _mul(frame.as_matrix().T, m - u) / max(.001, duration)

    def _noise(self, t, acc):
        # Use only samples whose timestamps have already passed.
        times = acc.times
        start = 0 if self.previous is None else times.searchsorted(self.previous[0], "right")
        end = times.searchsorted(t, "right")
        if end > start:
            changes = np.diff(acc.force[max(0, start-1):end], axis=0)
            amount = np.minimum(5., np.linalg.norm(changes, axis=1))
            for stamp, value in zip(times[max(1, start):end], amount):
                self.vibration.append((stamp, value))
                self.change_sum += value
        while self.vibration and self.vibration[0][0] <= t - 3.:
            self.change_sum -= self.vibration.popleft()[1]
        return self.change_sum / max(1, end - times.searchsorted(t - 3., "right"))

    def _predict(self, q, frame, dt, projection):
        _, old_q, old_frame, _, _ = self.previous
        mid = old_q * Rotation.from_rotvec(.5 * (old_q.inv() * q).as_rotvec())
        innovation = (old_frame.inv() * frame).as_rotvec()
        F = np.eye(9)
        F[:3, :3] *= np.exp(-dt / 180.)
        F[:3, 3:6] = -dt * _mul(projection, mid.as_matrix())
        self.x = _mv(F, self.x)
        self.x[:3] += _mv(projection, innovation)
        random_walk = np.repeat([.014**2, .00002**2, .001**2], 3)
        self.P = _mul(_mul(F, self.P), F.T) + np.diag(random_walk * dt)

    def _correct(self, dt, projection, mean, ref, up):
        delay = .5 * (self.span + self.chord)
        H = np.column_stack((projection, delay * _mul(projection, mean),
                             -_mul(_skew(ref), mean) / 9.81))
        innovation = np.cross(up, ref) - _mv(H, self.x)
        # Consecutive measurements overlap heavily. Increase their covariance
        # and attenuate large innovations to avoid locking onto one bad turn.
        variance = .004**2 * max(1., self.span / dt)
        variance *= max(1., np.linalg.norm(innovation) / .012)
        cross = _mul(self.P, H.T)
        S = _mul(H, cross) + np.eye(3) * variance
        K = np.linalg.solve(S, cross.T).T
        self.x += _mv(K, innovation)
        self.P -= _mul(K, cross.T)

    def advance(self, state, q, frame, valid, acc, speed, slow):
        t = state.time
        if self.previous is None:
            self.t0 = t
        dt = t - self.previous[0] if self.previous else 0.
        gyro = frame * q
        mean = self._mean_rotation(t, dt, gyro, frame)
        vibration = self._noise(t, acc)
        _, up, ready, velocity = self.gravity.update(self.velocity.update(state), frame)
        if ready:
            self.reference += np.exp(-(t - self.t0) / 5.) * up
        ref = _unit(self.reference)
        projection = np.eye(3) - np.outer(ref, ref)
        if self.previous and valid and self.previous[4] and dt <= 1.:
            self._predict(q, frame, dt, projection)
        else:
            self.x[:3] = 0.
        self.previous = t, q, frame, gyro.as_matrix(), valid
        # The frozen model suppresses the slow branch until the long window
        # supplies its first observation. Other gravity updates remain active.
        dynamic = np.zeros(3)
        if ready:
            self._correct(dt, projection, mean, ref, up)
            dynamic = cap(_mv(projection, self.x[:3]), .065) / (1. + (velocity / 3.)**4)
        self.weight = speed**2 / (speed**2 + .5**2) / (1. + (vibration / 2.)**2)
        return slow + self.weight * (dynamic - slow)
