"""Causal pitch and roll correction after the triplet fit, before gravity alignment."""

from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation


class GyroTilt:
    """Track short-term rotation disagreement in world coordinates.

    Memory grows where the existing gravity estimate loses weight. A common
    rotation of the IMU reference cancels in consecutive gyro increments.
    Only the component perpendicular to the previous gravity estimate changes
    the pose. This preserves the independent heading update to first order.
    """

    def __init__(self, *, speed_mps=3.0, short_s=1.0, long_s=15.0, max_rad=0.05):
        if not np.isfinite([speed_mps, short_s, long_s, max_rad]).all() or not (
            speed_mps > 0 and 0 < short_s <= long_s and max_rad > 0
        ):
            raise ValueError("Invalid tilt memory parameters")
        self.speed = speed_mps
        self.short = short_s
        self.long = long_s
        self.limit = max_rad
        self.previous = None
        self.last_frame = None
        self.travel = 0.0
        self.history = deque()
        self.residual = np.zeros(3)
        self.delta = np.zeros(3)
        self.tau = short_s

    def advance(self, pose, gyro_xyzw, valid, previous_impulse):
        t = pose[0]
        if not np.isfinite(pose).all() or (
            self.previous is not None and t <= self.previous[0]
        ):
            raise ValueError("Expected finite poses with increasing timestamps")
        rot = Rotation.from_quat(pose[4:])
        frame = rot * Rotation.from_quat(gyro_xyzw).inv() if valid else None
        if self.previous is None:
            self.pos = pose[1:4].copy()
            self.previous = pose.copy()
            self.last_frame = frame
            self.history.append((t, 0.0))
            return pose.copy()
        dt = t - self.previous[0]
        step = pose[1:4] - self.previous[1:4]
        self.travel += np.linalg.norm(step)
        self.history.append((t, self.travel))
        while self.history[0][0] < t - 5.0:
            self.history.popleft()
        t0, d0 = self.history[0]
        speed = (self.travel - d0) / max(0.001, t - t0)
        gravity_weight = 1.0 / (1.0 + (speed / self.speed) ** 4)
        self.tau = self.short * gravity_weight + self.long * (1.0 - gravity_weight)
        correction = np.zeros(3)
        if frame is None or self.last_frame is None or dt > self.short:
            self.residual.fill(0.0)
        else:
            innovation = (self.last_frame * frame.inv()).as_rotvec()
            self.residual = np.exp(-dt / self.tau) * (self.residual + innovation)
            magnitude = np.linalg.norm(previous_impulse)
            if magnitude > 1.0e-8 and np.isfinite(magnitude):
                up = previous_impulse / magnitude
                tilt = self.residual - up * (up @ self.residual)
                correction = tilt * min(
                    1.0, self.limit / max(np.linalg.norm(tilt), 1.0e-9)
                )
        # Rotate the step around its origin. Never rescale a metric step.
        self.pos += Rotation.from_rotvec(0.5 * (self.delta + correction)).apply(step)
        self.previous = pose.copy()
        self.delta = correction
        self.last_frame = frame
        return np.r_[t, self.pos, (Rotation.from_rotvec(correction) * rot).as_quat()]
