"""One-pass update using only input already seen at completion of an IMU block."""

import numpy as np
from state import residual


class StereoState:
    def __init__(self, size=25, skip=0):
        self.skip = skip
        self.size = size
        self.mu = 0.0
        self.var = 0.25**2
        self.pending = []
        self.trace = []

    def append(self, row):
        if self.skip > 0:
            self.skip -= 1
            return
        self.pending.append(row)
        if len(self.pending) < self.size:
            return
        b = np.array(self.pending)
        self.pending.clear()
        change, sd, acc, vis, lever = residual(b, b, b, "inertial")
        usable = (
            b[:, 12].mean() >= 0.7
            and b[:, 13].min() > 0
            and lever > 0.025
            and acc > 0.15
        )
        self.var = min(0.25**2, self.var + 0.015**2 * (b[-1, 1] - b[0, 0]))
        if usable:
            r = (2 * sd) ** 2 + 0.08**2
            innovation = np.clip(
                change, -2 * np.sqrt(r + self.var), 2 * np.sqrt(r + self.var)
            )
            gain = self.var / (r + self.var)
            self.mu = np.clip(self.mu + gain * innovation, -0.5, 0.5)
            self.var *= 1 - gain
        self.trace.append(
            [b[-1, 1], int(usable), self.mu, np.sqrt(self.var), acc, change]
        )


class Consensus:
    """Compare grids with offset boundaries, without adding their precisions."""

    def __init__(self, shrink):
        self.filters = [
            (int(size * i / 5), StereoState(size))
            for size in (20, 25, 30)
            for i in range(5)
        ]
        self.shrink = shrink
        self.mu = 0.0
        self.count = 0
        self.trace = []

    def append(self, row):
        for start, filt in self.filters:
            if self.count < start:
                continue
            corrected = row.copy()
            # First-order velocity transport from applied to hypothetical offset.
            corrected[2:5] *= (1 - 0.11 * filt.mu) / (1 - 0.11 * self.mu)
            filt.append(corrected)
        self.count += 1
        data = np.array([f.mu for _, f in self.filters])
        mu = np.median(data)
        spread = np.mean((data - mu) ** 2)
        if self.shrink:
            mu *= mu**2 / (mu**2 + spread + 0.1**2)
        self.mu = mu
        self.trace.append([row[1], 1, mu, np.sqrt(spread)])


def create(mode):
    if mode in ("live_pool", "live_guard"):
        return Consensus(mode == "live_guard")
    if "phase" in mode:
        return StereoState(skip=int(mode.split("phase")[1]))
    return StereoState({"live20": 20, "live30": 30}.get(mode, 25))
