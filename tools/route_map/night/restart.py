"""Recover a rigid transform between arbitrary local odometry and a frozen map.

A query must be paired with the local pose at image exposure. No published map
poses until independent observations agree. A session must not span an odometry
reset. Units are metres, quaternions xyzw, body convention as in Localizer.
"""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation
from tools.route_map.fusion import qualified
from tools.route_map.night.heading import Config, PoseFeedback


def validate(x):
    if np.shape(x) != (8,) or not np.isfinite(x).all() or np.linalg.norm(x[4:]) < 1e-10:
        raise ValueError("Expected finite TUM pose")


def transform(x, r, b):
    return np.r_[x[0], r.apply(x[1:4]) + b, (r * Rotation.from_quat(x[4:])).as_quat()]


class Restart:
    def __init__(self):
        self.map_R = None
        self.map_b = None
        self.evidence = deque(maxlen=6)
        self.last_frame = self.last_query = None
        self.first = None
        self.filter = PoseFeedback(Config(gain=0.2, relative_gate=True))

    def push(self, pose, obs, now):
        validate(pose)
        if (
            not np.isfinite(now)
            or now < pose[0]
            or not np.isfinite(obs[2])
            or abs(obs[2] - pose[0]) > 2e-6
        ):
            raise ValueError("Mismatched timestamp")
        if self.last_query is not None and pose[0] <= self.last_query:
            raise ValueError("Repeated or late observation")
        self.last_query = pose[0]
        if now - pose[0] > 2.0 or not qualified(obs):
            return
        validate(obs[2:10])
        if self.map_R is not None:
            self.filter.push(transform(pose, self.map_R, self.map_b), obs, now)
            return
        while self.evidence and pose[0] - self.evidence[0][0] > 5.0:
            self.evidence.popleft()
        q = Rotation.from_quat(obs[6:10]) * Rotation.from_quat(pose[4:]).inv()
        self.evidence.append((pose[0], q, pose[1:4].copy(), obs[3:6].copy()))
        if len(self.evidence) < 3:
            return
        # Compare all candidates about the latest local position. Computing
        # translations at the origin would be ill-conditioned after a long trip.
        pivot = pose[1:4]
        points = np.array([p + r.apply(pivot - x) for _, r, x, p in self.evidence])
        angles = np.array([(r * q.inv()).as_rotvec() for _, r, _, _ in self.evidence])
        ok = (np.linalg.norm(angles, axis=1) < np.deg2rad(3)) & (
            np.linalg.norm(points - points[-1], axis=1) < 0.25
        )
        if ok.sum() < 3:
            return
        span = np.ptp(np.array([v[0] for v in self.evidence])[ok])
        if span < 1.0:
            return
        self.map_R = Rotation.from_rotvec(np.median(angles[ok], axis=0)) * q
        self.map_b = np.median(points[ok], axis=0) - self.map_R.apply(pivot)
        self.first = now
        self.evidence.clear()

    def step(self, pose):
        validate(pose)
        if self.last_frame is not None and pose[0] <= self.last_frame:
            raise ValueError("Non-monotone clock")
        self.last_frame = pose[0]
        if self.map_R is None or pose[0] < self.first:
            return None
        return self.filter.advance(transform(pose, self.map_R, self.map_b))
