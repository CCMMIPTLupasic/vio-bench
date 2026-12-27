from collections import deque

import numpy as np


class MotionScale:
    """Scale evidence from quadratic velocity and integrated acceleration contrasts."""

    def __init__(self):
        self.recent = deque()
        self.info = self.rhs = 0.0

    @staticmethod
    def _measure(nodes):
        if len(nodes) < 5:
            return 0.0, 0.0
        t = np.array([u.time for u in nodes])
        t -= t.mean()
        w = t * t
        w -= w.mean()
        w -= t * (np.dot(t, w) / np.dot(t, t))
        w /= 0.5 * np.sum(np.abs(w))
        v = np.einsum("i,ij->j", w, np.array([u.velocity for u in nodes]))
        f = np.einsum("i,ij->j", w, np.array([u.force_mean for u in nodes]))
        m = 0.5 * (v + f)
        energy = m @ m
        shift = ((f - v) @ m) / max(energy, 1.0e-12)
        cross = f - v - shift * m
        noise = 0.06**2
        weight = energy / (noise + cross @ cross) * energy / (energy + noise)
        return shift, weight

    def update(self, nodes):
        t = nodes[-1].time
        if (
            not self.recent
            or t - self.recent[-1].time >= 1.0
            or self.recent[-1].time < nodes[0].time
        ):
            self.info = self.rhs = 0.0
            self.recent.clear()
            self.recent.extend(list(nodes)[:-1])
        dt = t - self.recent[-1].time
        self.recent.append(nodes[-1])
        while t - self.recent[0].time > 6.0:
            self.recent.popleft()
        if t - self.recent[0].time >= 0.8 * 6.0 and len(self.recent) >= 5:
            u, a = self._measure([n for n in self.recent if t - n.time <= 3.0])
            v, b = self._measure(self.recent)
            shift = 0.5 * (u + v)
            weight = 2 * a * b / (a + b + 1.0e-12)
            weight /= 1.0 + ((u - v) / 0.10) ** 2
            weight /= 1.0 + (shift / 0.20) ** 2
            decay = np.exp(-dt / 45.0 * min(1.0, weight / 10.0))
            self.info = decay * self.info + weight * dt / 3.0
            self.rhs = decay * self.rhs + shift * weight * dt / 3.0
        return self.rhs / (0.05**-2 + self.info)
