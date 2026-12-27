"""Smooth delayed map corrections. No lookahead, no change to the original odometry."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
from tools.route_map.fusion import qualified, rate_limit


@dataclass(frozen=True)
class Config:
    mode: str = "rotation"
    weight: float = 1.0
    gain: float = 0.4
    tau: float = 0.4
    speed: float = 0.06
    persistence: float = 0.0
    extrapolate: float = 0.0
    min_support: int = 3
    max_age: float = 6.0
    max_angle: float = 10.0
    radius: float = 0.20
    guard: float = 1.0
    step: float = 0.12
    relative_gate: bool = False


def normal(tr):
    p = tr[:, 1:4]
    _, s, V = np.linalg.svd(p - p.mean(0), full_matrices=False)
    if s[1] < max(0.25, s[2] * 2):
        return None
    return V[-1]


def limit(d, r):
    return d * min(1, r / max(np.linalg.norm(d), 1e-14))


class PoseFeedback:
    """Corrections are applied about the current position. Never rotate around the map origin."""

    def __init__(self, cfg, axis=None):
        self.cfg = cfg
        self.axis = axis
        if cfg.mode not in (
            "translation",
            "rotation",
            "yaw",
            "pose_only",
            "motion_only",
        ):
            raise ValueError("Unknown mode")
        self.rotation = np.zeros(3)
        self.att = np.zeros(3)
        self.target = np.zeros(3)
        self.delta = np.zeros(3)
        self.rate = np.zeros(3)
        self.recent = deque(maxlen=5)
        self.last = None
        self.n = 0
        self.nr = 0
        self.hist = deque()
        self.latest = None

    def push(self, pose, row, t):
        cfg = self.cfg
        if not qualified(row):
            return
        if abs(row[2] - pose[0]) > 2e-6 or t < row[2]:
            raise ValueError("Image and odometry timestamps do not agree")
        delta = row[3:6] - pose[1:4]
        q = (
            Rotation.from_quat(row[6:10]) * Rotation.from_quat(pose[4:8]).inv()
        ).as_rotvec()
        residual = q
        if cfg.relative_gate:
            residual = (
                Rotation.from_rotvec(q) * Rotation.from_rotvec(self.att).inv()
            ).as_rotvec()
        if (
            np.linalg.norm(residual) > np.radians(cfg.max_angle)
            or np.linalg.norm(delta - self.target) > cfg.guard
        ):
            return
        while self.recent and row[2] - self.recent[0][0] > cfg.max_age:
            self.recent.popleft()
        self.recent.append((row[2], delta, q, pose[1:4]))
        if len(self.recent) < cfg.min_support:
            return
        a = np.array([v[1] for v in self.recent])
        med = np.median(a, axis=0)
        use = np.linalg.norm(a - med, axis=1) < cfg.radius
        if use.sum() < cfg.min_support:
            return
        self.n += 1
        if cfg.mode != "translation":
            w = np.array([v[2] for v in self.recent])[use]
            phi = np.median(w, axis=0)
            good = np.linalg.norm(w - phi, axis=1) < np.deg2rad(2)
            if good.sum() >= cfg.min_support:
                if cfg.mode == "yaw":
                    phi = (
                        np.dot(phi, self.axis) * self.axis
                        if self.axis is not None
                        else np.zeros(3)
                    )
                phi = cfg.weight * phi
                self.rotation += limit(
                    (phi - self.rotation) * cfg.gain, np.deg2rad(1.0)
                )
                self.nr += 1
                self.latest = t
                if cfg.extrapolate:
                    while self.hist and t - self.hist[0][0] > 30:
                        self.hist.popleft()
                    self.hist.append((t, phi))
                    if len(self.hist) >= 7 and t - self.hist[0][0] >= 10:
                        x = np.array([v[0] - t for v in self.hist])
                        y = np.array([v[1] for v in self.hist])
                        slopes = (y[-3:].mean(0) - y[:3].mean(0)) / (
                            x[-3:].mean() - x[:3].mean()
                        )
                        self.rate = limit(slopes, np.deg2rad(0.05)) * cfg.extrapolate
        self.target += limit((med - self.target) * cfg.gain, cfg.step)

    def advance(self, pose):
        if self.last is None:
            self.last = pose.copy()
            return pose.copy()
        dt = pose[0] - self.last[0]
        if dt <= 0 or not np.isfinite(dt):
            raise ValueError("Non-monotone clock")
        cfg = self.cfg
        old = self.att
        if self.latest is not None:
            age = pose[0] - self.latest
            ref = self.rotation + self.rate * min(age, 10)
            if cfg.persistence > 0 and age > cfg.persistence:
                ref = ref * np.exp(-(age - cfg.persistence) / cfg.persistence)
            self.att = rate_limit(self.att, ref, dt, 0.5, np.deg2rad(1.0))
        if self.nr and cfg.mode != "pose_only":
            v = pose[1:4] - self.last[1:4]
            change = Rotation.from_rotvec(0.5 * (old + self.att)).apply(v) - v
            self.delta += change
            self.target += change
        self.delta = rate_limit(self.delta, self.target, dt, cfg.tau, cfg.speed)
        out = pose.copy()
        if self.nr and cfg.mode != "motion_only":
            out[4:8] = (
                Rotation.from_rotvec(self.att) * Rotation.from_quat(pose[4:8])
            ).as_quat()
        out[1:4] += self.delta
        self.last = pose.copy()
        return out


def replay(tr, rows, cfg=Config(), delay=0.2, axis=None):
    if delay < 0 or not np.isfinite(delay) or np.any(np.diff(rows[:, 2]) <= 0):
        raise ValueError("Invalid delay or clock")
    state = PoseFeedback(cfg, axis)
    out = tr.copy()
    diag = np.zeros((len(tr), 11))
    if not len(rows):
        return out, diag
    start = max(0, np.searchsorted(tr[:, 0], rows[0, 2]) - 2)
    j = 0
    for i in range(start, len(tr)):
        pose = tr[i]
        while j < len(rows) and rows[j, 2] + delay <= pose[0]:
            r = rows[j]
            if not (0 <= r[1] <= i and int(r[1]) == r[1]):
                raise ValueError("Invalid source")
            state.push(tr[int(r[1])], r, pose[0])
            j += 1
        out[i] = state.advance(pose)
        diag[i] = np.r_[state.n, state.nr, state.att, state.rate, state.delta]
    return out, diag
