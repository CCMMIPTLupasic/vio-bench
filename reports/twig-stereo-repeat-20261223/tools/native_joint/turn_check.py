"""Cross-check heading gain with a second pose solver on completed KLT packets."""

from collections import deque

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .turn_gain import TurnGain, _fit


def _rotation(rows, K):
    """Object-to-camera transform from inverse depth and pixel correspondences."""
    rows = rows[np.isfinite(rows).all(axis=1) & (rows[:, 6] > 0)]
    if len(rows) < 20:
        return None
    rays = (rows[:, 2:4] - K[:2, 2]) / np.diag(K)[:2]
    xyz = np.column_stack((rays, np.ones(len(rows)))) / rows[:, 6, None]
    uv = rows[:, 4:6].copy()
    try:
        ok, r, t, idx = cv2.solvePnPRansac(
            xyz, uv, K, None, iterationsCount=60, reprojectionError=1.5,
            confidence=0.995, flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or idx is None or len(idx) < max(16, 0.4 * len(rows)):
            return None
        keep = idx[:, 0]
        r, _ = cv2.solvePnPRefineLM(xyz[keep], uv[keep], K, None, r, t)
    except cv2.error:
        return None
    if np.isfinite(r).all():
        return Rotation.from_rotvec(r.ravel())
    return None


def confirmed_gain(k, m, spread, threshold=3.0):
    """Require the graph correction to reduce the discrepancy seen by PnP."""
    if (0 < abs(k) < 0.10 and threshold * spread < abs(m) < 0.10
            and abs(k - m) < abs(m)):
        return 0.5 * (k + m)
    return 0.0


class CheckedTurn(TurnGain):
    """Use only previously completed packets. Never revise emitted poses."""

    def __init__(self, body_from_camera, K):
        super().__init__(body_from_camera)
        self.K = np.asarray(K, dtype=float)
        self.samples = deque(maxlen=1024)
        self.start = None
        self.check_fit = None

    def observe(self, pose, raw):
        if pose[0] - self.last > 1.0:
            self.samples.clear()
            self.start = self.check_fit = None
        super().observe(pose, raw)

    def packet(self, pose, raw, points):
        previous = self.start
        self.start = (pose.copy(), raw)
        if previous is None or points is None or len(points) == 0:
            return
        before, gyro = previous
        dt = pose[0] - before[0]
        if dt <= 0 or np.linalg.norm(pose[1:4] - before[1:4]) <= 0.15 * dt:
            return
        rows = np.asarray(points, dtype=float)
        motions = []
        for i in (0, 1):
            use = (rows[:, 0] == i) & (rows[:, 1] == i + 1)
            r = _rotation(rows[use], self.K)
            if r is None:
                return
            motions.append(r)
        # Camera motion is the inverse of the coordinate transform.
        visual = (motions[1] * motions[0]).inv().as_rotvec()[1] / dt
        imu = (gyro.inv() * raw).as_rotvec() @ self.axes[:, 1] / dt
        self.samples.append((imu, visual - imu))

    def update(self):
        super().update()
        self.check_fit = None
        if not self.gain or len(self.samples) < 10:
            self.gain = 0.0
            return
        self.check_fit = _fit(*np.asarray(self.samples).T)
        self.gain = confirmed_gain(self.gain, *self.check_fit, self.threshold)
