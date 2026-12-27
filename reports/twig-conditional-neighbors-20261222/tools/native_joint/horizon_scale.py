"""Small causal correction in the Balanced output path. Never edits the graph."""

from collections import deque
import numpy as np


class HorizonScale:
    """Transport only the displacement since the most recent settled pose."""

    def __init__(self, span_s=1.0, prior_m=0.5, reference_m=1.0, clip=0.12):
        if not (
            np.isfinite([span_s, prior_m, reference_m, clip]).all()
            and min(span_s, prior_m, reference_m, clip) > 0
        ):
            raise ValueError("Invalid scale window")
        self.span = span_s
        self.prior = prior_m
        self.reference = reference_m
        self.clip = clip
        self.window = deque()
        self.factor = 1.0

    def update(self, t, native, corrected):
        a, b = np.asarray(native, float), np.asarray(corrected, float)
        if a.shape != (3,) or b.shape != (3,) or not np.isfinite(np.r_[t, a, b]).all():
            raise ValueError("Need a timestamp and two finite positions")
        if self.window and t <= self.window[-1][0]:
            raise ValueError("Expected strictly increasing timestamps")
        if self.window and t - self.window[-1][0] > self.span:
            self.window.clear()
        self.window.append((t, a.copy(), b.copy()))
        while len(self.window) > 1 and self.window[1][0] <= t - self.span:
            self.window.popleft()
        if len(self.window) < 2:
            self.factor = 1.0
            return self.factor
        q = np.array([v[1:] for v in self.window])
        u, v = np.linalg.norm(np.diff(q, axis=0), axis=-1).T
        w = np.minimum(
            1.0, self.clip / np.maximum(np.abs(v / np.maximum(u, 1.0e-8) - 1.0), 1.0e-6)
        )
        w[u < 1.0e-6] = 0.0
        gain = (w @ v + self.prior) / (w @ u + self.prior)
        distance = np.linalg.norm(a - self.window[0][1])
        confidence = 1.0 / (1.0 + (self.reference / max(distance, 1.0e-6)) ** 4)
        self.factor = 1.0 + confidence * (gain - 1.0)
        return self.factor

    def apply(self, output):
        if not len(output) or not self.window:
            return output
        t, _, c = self.window[-1]
        if output[0, 0] < t:
            raise ValueError("Future anchor")
        p = output.copy()
        p[:, 1:4] = c + self.factor * (p[:, 1:4] - c)
        return p
