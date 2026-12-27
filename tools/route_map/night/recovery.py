"""Re-establish row heading after a failed turn, without changing old poses."""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation
from tools.route_map.night.canopy import wrap
from tools.route_map.night.steer import RowDirection
from tools.route_map.night.weather import FINAL


class Reacquire(RowDirection):
    """Propose a new branch only from consistent rows across a new stretch of motion."""

    def __init__(self, policy=FINAL):
        super().__init__(policy)
        self.pending = deque(maxlen=50)
        self.recoveries = []
        self.last_good = None

    def observe(self, x, f):
        if self.direction is None:
            super().observe(x, f)
            if self.direction is not None:
                self.last_good = x[0]
            return
        if (
            not np.isfinite(f).all()
            or f[1] < self.p.threshold
            or f[4] < self.p.contrast
            or not 0.4 < f[2] < 0.90
            or abs(f[2] - self.spacing) > 0.15 * self.spacing
        ):
            return
        rot = Rotation.from_quat(x[4:8])
        sight = rot.apply([np.sin(f[0]), 0, np.cos(f[0])])
        phi = np.arctan2(sight[0], sight[2])
        err = wrap(self.direction - phi - self.angle)
        if abs(err) <= np.deg2rad(24):
            self.pending.clear()
            self.last_good = x[0]
            super().observe(x, f)
            return
        if x[0] - self.last_good < 5 or abs(err) > np.deg2rad(60):
            self.pending.clear()
            return
        val = self.angle + err
        if self.pending:
            t, _, prev = self.pending[-1]
            if x[0] - t > 4 or abs(prev - val) > np.deg2rad(4):
                self.pending.clear()
        self.pending.append((x[0], self.dist, val))
        if len(self.pending) < 4 or self.dist - self.pending[0][1] < 4:
            return
        vals = np.array([v[2] for v in self.pending])
        med = np.median(vals)
        if np.ptp(vals) > np.deg2rad(8):
            self.pending.popleft()
            return
        self.recoveries.append((x[0], self.angle, med))
        self.target = med
        self.last_good = x[0]
        self.updates += 1
        self.pending.clear()
        self.recent.clear()
