"""Translation-only feedback to the map frame. Retain the odometry frame for control."""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation


def qualified(row):
    return bool(
        np.isfinite(row).all()
        and row[10] >= 12
        and row[11] > 0.2
        and row[12] > 25
        and row[14] >= 2
    )


class MapOffset:
    def __init__(self, gain=0.4, length=5, max_age=6.0, max_step=0.12):
        self.offset = np.zeros(3)
        self.recent = deque(maxlen=length)
        self.gain = gain
        self.max_age = max_age
        self.max_step = max_step

    def push(self, pose, row):
        if not qualified(row):
            return False
        if abs(row[2] - pose[0]) > 2e-6:
            raise ValueError("Mismatched image and odometry timestamps")
        rot = Rotation.from_quat(row[6:10]) * Rotation.from_quat(pose[4:8]).inv()
        delta = row[3:6] - pose[1:4]
        if (
            rot.magnitude() > np.deg2rad(10)
            or np.linalg.norm(delta - self.offset) > 1.0
        ):
            return False
        while self.recent and row[2] - self.recent[0][0] > self.max_age:
            self.recent.popleft()
        self.recent.append((row[2], delta))
        if len(self.recent) < 3:
            return False
        med = np.median([d for _, d in self.recent], axis=0)
        if sum(np.linalg.norm(d - med) < 0.20 for _, d in self.recent) < 3:
            return False
        dp = (med - self.offset) * self.gain
        self.offset += dp * min(1.0, self.max_step / max(np.linalg.norm(dp), 1.0e-10))
        return True


def fuse(tr, rows, delay=0.20, smooth=False, **kwargs):
    if not np.isfinite(delay) or delay < 0:
        raise ValueError("Invalid delay")
    if len(tr) == 0 or not np.isfinite(tr[:, :8]).all():
        raise ValueError("Missing odometry")
    if not np.isfinite(rows[:, :3]).all():
        raise ValueError("Missing timestamps")
    if np.any(np.diff(rows[:, 2]) <= 0) or np.any(np.diff(tr[:, 0]) <= 0):
        raise ValueError("Nonmonotonic input")
    out = tr.copy()
    state = MapOffset(**kwargs)
    j = 0
    epochs = []
    applied = np.zeros(3)
    for i, pose in enumerate(tr):
        while j < len(rows) and rows[j, 2] + delay <= pose[0]:
            r = rows[j]
            if not (0 <= r[1] <= i):
                raise ValueError("Invalid source index")
            if state.push(tr[int(r[1])], r):
                epochs.append(i)
            j += 1
        if smooth:
            dt = pose[0] - tr[max(i - 1, 0), 0]
            applied = rate_limit(applied, state.offset, dt)
        else:
            applied = state.offset
        out[i, 1:4] += applied
    return out, epochs


def rate_limit(applied, target, dt, tau=0.4, max_speed=0.06):
    """Smooth only the map-to-odometry transform, never the underlying motion."""
    if dt < 0 or tau <= 0 or max_speed <= 0:
        raise ValueError("Invalid rate limit")
    change = (target - applied) * (-np.expm1(-dt / tau))
    return applied + change * min(
        1.0, max_speed * dt / max(1e-10, np.linalg.norm(change))
    )
