"""Estimate a proportional heading discrepancy on moving, non-overlapping intervals."""

from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation


def _fit(x, y):
    """Robust intercept and slope. The spread is an internal scale, not a calibrated CI."""
    intercept = float(np.median(y))
    slope = 0.0
    for _ in range(6):
        residual = y - intercept - x * slope
        scale = max(0.001, 1.4826 * np.median(np.abs(residual)))
        weight = 1 / np.sqrt(1 + (residual / (1.5 * scale)) ** 2)
        xm = weight @ x / weight.sum()
        ym = weight @ y / weight.sum()
        info = (weight * (x - xm)) @ (x - xm) + (scale / 0.03) ** 2
        slope = ((weight * (x - xm)) @ (y - ym)) / info
        intercept = ym - slope * xm
    return slope, scale / np.sqrt(info)


class TurnGain:
    """Adjust future heading increments only when two distinct axes disagree.

    A comparable mismatch on both camera axes can reflect visual scale error.
    Require evidence of an axis-specific discrepancy on two consecutive fits.
    The visual estimate itself may already include gyro information.
    """

    def __init__(self, body_from_camera, *, span=0.5, threshold=3.0):
        if not np.isfinite([span, threshold]).all() or min(span, threshold) <= 0:
            raise ValueError("Expected positive turn span and threshold")
        self.axes = np.asarray(body_from_camera, float)
        if self.axes.shape != (3, 3) or not np.isfinite(self.axes).all():
            raise ValueError("Expected a finite body-from-camera rotation")
        self.span = span
        self.threshold = threshold
        self.history = deque(maxlen=1024)
        self.left = None
        self.last = -np.inf
        self.candidate = 0.0
        self.gain = 0.0
        self.fit = None

    def observe(self, pose, raw):
        t = pose[0]
        if t <= self.last or not np.isfinite(pose).all():
            raise ValueError("Expected finite poses with increasing timestamps")
        if t - self.last > 1.0:
            self.left = None
            self.history.clear()
            self.candidate = self.gain = 0.0
            self.fit = None
        self.last = t
        if self.left is None:
            self.left = (pose.copy(), raw)
            return
        before, gyro = self.left
        dt = t - before[0]
        if dt < self.span:
            return
        self.left = (pose.copy(), raw)
        if np.linalg.norm(pose[1:4] - before[1:4]) <= 0.15 * dt:
            return
        start, end = Rotation.from_quat([before[4:], pose[4:]])
        imu = (gyro.inv() * raw).as_rotvec() @ self.axes / dt
        visual = (start.inv() * end).as_rotvec() @ self.axes / dt
        self.history.append((imu[:2], visual[:2] - imu[:2]))

    def update(self):
        if len(self.history) < 10:
            self.candidate = self.gain = 0.0
            self.fit = None
            return
        data = np.asarray(self.history)
        kx, sx = _fit(data[:, 0, 0], data[:, 1, 0])
        ky, sy = _fit(data[:, 0, 1], data[:, 1, 1])
        self.fit = (kx, sx, ky, sy)
        accept = (
            abs(kx) < abs(ky) < 0.10
            and abs(ky) >= self.threshold * sy
            and abs(ky - kx) >= self.threshold * np.hypot(sx, sy)
        )
        self.gain = ky if accept and self.candidate * ky > 0 else 0.0
        self.candidate = ky if accept else 0.0

    def correct(self, anchor, increment, up, forward):
        if self.gain == 0.0:
            return increment
        a, b = anchor.apply(forward), (anchor * increment).apply(forward)
        a -= (a @ up) * up
        b -= (b @ up) * up
        if min(np.linalg.norm(a), np.linalg.norm(b)) <= 0.4:
            return increment
        turn = np.arctan2(np.cross(a, b) @ up, a @ b)
        return (
            Rotation.from_rotvec(anchor.inv().apply(up) * (self.gain * turn))
            * increment
        )
