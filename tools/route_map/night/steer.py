"""Causal low-crop motion correction. The ground-normal component of rotation is observable."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
from tools.route_map.night.canopy import wrap


@dataclass(frozen=True)
class Policy:
    gain: float = 0.4
    deg_per_second: float = 4.0
    deadband: float = 0.5
    support: int = 3
    activation: int = 8
    threshold: float = 0.20
    contrast: float = 0.07
    turns_only: bool = False
    rotate_output: bool = True
    unwrap: bool = True


class RowDirection:
    def __init__(self, policy=Policy()):
        self.p = policy
        self.direction = None
        self.history = deque(maxlen=50)
        self.recent = deque(maxlen=policy.support)
        self.spacing = None
        self.dist = 0.0
        self.last = None
        self.corrected = None
        self.angle = 0.0
        self.target = 0.0
        self.updates = 0
        self.sign = 1

    def observe(self, x, f):
        t = x[0]
        cfg = self.p
        if (
            not np.isfinite(f).all()
            or f[1] < cfg.threshold
            or f[4] < cfg.contrast
            or not 0.4 < f[2] < 0.90
        ):
            return
        rot = Rotation.from_quat(x[4:8])
        sight = rot.apply([np.sin(f[0]), 0, np.cos(f[0])])
        phi = np.arctan2(sight[0], sight[2])
        if self.direction is None:
            if self.history and (
                t - self.history[-1][0] > 5
                or abs(wrap(phi - self.history[-1][1])) > np.deg2rad(6)
            ):
                self.history.clear()
            self.history.append((t, phi, f[2], self.dist))
            if (
                len(self.history) < cfg.activation
                or self.dist - self.history[0][3] < 3.0
            ):
                return
            h = np.array(self.history)
            s = np.median(h[:, 2])
            center = h[0, 1] + np.median(wrap(h[:, 1] - h[0, 1]))
            if np.median(np.abs(h[:, 2] - s)) > 0.05 or np.median(
                abs(wrap(h[:, 1] - center))
            ) > np.deg2rad(2):
                return
            self.direction = center
            self.spacing = s
            return
        if abs(f[2] - self.spacing) > 0.15 * self.spacing:
            return
        # Pick the equivalent unoriented line closest to the previously applied correction.
        delta = wrap(self.direction - phi)
        if cfg.unwrap:
            delta = self.angle + wrap(delta - self.angle)
        sign = 1 if np.cos(phi - self.direction) > 0 else -1
        if abs(wrap(delta - self.angle)) > np.deg2rad(24):
            return
        if self.recent and (
            sign != self.recent[-1][2]
            or t - self.recent[-1][0] > 4
            or abs(wrap(delta - self.recent[-1][1])) > np.deg2rad(4)
        ):
            self.recent.clear()
        self.recent.append((t, delta, sign))
        if len(self.recent) < cfg.support or (cfg.turns_only and sign == self.sign):
            return
        val = np.median([a[1] for a in self.recent])
        if abs(val - self.target) < np.deg2rad(cfg.deadband):
            return
        self.target += cfg.gain * (val - self.target)
        self.sign = sign
        self.updates += 1

    def step(self, x, f=None):
        x = np.array(x, float, copy=True)
        if x.shape != (8,) or not np.isfinite(x).all():
            raise ValueError("Missing pose")
        if self.last is not None:
            dt = x[0] - self.last[0]
            if dt <= 0:
                raise ValueError("Camera clock did not advance")
            self.dist += np.linalg.norm(x[1:4] - self.last[1:4])
            max_step = np.deg2rad(self.p.deg_per_second) * dt
            self.angle += np.clip(self.target - self.angle, -max_step, max_step)
        if f is not None:
            self.observe(x, f)
        out = x.copy()
        if self.updates:
            r = Rotation.from_rotvec([0, self.angle, 0])
            if self.p.rotate_output:
                out[4:] = (r * Rotation.from_quat(x[4:])).as_quat()
            out[1:4] = self.corrected + r.apply(x[1:4] - self.last[1:4])
        self.last = x
        self.corrected = out[1:4].copy()
        return out


def apply(tr, ids, features, policy=Policy()):
    obj = RowDirection(policy)
    out = tr.copy()
    diag = np.zeros((len(tr), 4))
    j = 0
    for i, x in enumerate(tr):
        f = None
        if j < len(ids) and ids[j] == i:
            f = features[j]
            j += 1
        out[i] = obj.step(x, f)
        diag[i] = obj.angle, obj.target, obj.updates, obj.direction is not None
    if j != len(ids):
        raise ValueError("Check feature indices")
    return out, diag


def batch(tr, ids, features, policy=Policy()):
    # Same state on a sparse feature clock, including distance between observations.
    obj = RowDirection(policy)
    x = tr[:, 1:4]
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    diag = np.zeros((len(tr), 4))
    ang = 0.0
    last = 0
    for i, f in zip(ids, features):
        if i > 0:
            dt = tr[last + 1 : i + 1, 0] - tr[last, 0]
            step = np.radians(policy.deg_per_second) * dt
            angles = ang + np.clip(obj.target - ang, -step, step)
            diag[last + 1 : i + 1, 0] = angles
            diag[last + 1 : i + 1, 1:] = [
                obj.target,
                obj.updates,
                obj.direction is not None,
            ]
            ang = angles[-1]
        obj.dist = dist[i]
        obj.angle = ang
        obj.observe(tr[i], f)
        diag[i] = ang, obj.target, obj.updates, obj.direction is not None
        last = i
    dt = tr[last + 1 :, 0] - tr[last, 0]
    step = np.radians(policy.deg_per_second) * dt
    diag[last + 1 :, 0] = ang + np.clip(obj.target - ang, -step, step)
    diag[last + 1 :, 1:] = [obj.target, obj.updates, obj.direction is not None]
    out = tr.copy()
    if obj.updates:
        rot = Rotation.from_rotvec(diag[:, 0, None] * np.array([0.0, 1.0, 0.0]))
        out[1:, 1:4] = x[0] + np.cumsum(rot[1:].apply(np.diff(x, axis=0)), axis=0)
        if policy.rotate_output:
            out[:, 4:8] = (rot * Rotation.from_quat(tr[:, 4:8])).as_quat()
    return out, diag
