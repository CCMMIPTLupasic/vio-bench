"""One-sided sensor-velocity prediction. Ground truth is never loaded here."""

import numpy as np
from scipy.spatial.transform import Rotation
from mixture import norm


def inertial(z):
    t = z["ts"]
    s = z["stamps"]
    b = int(z["start"])
    cuts = np.unique(np.r_[t[b:], s[(s > t[b]) & (s < t[-1])]])
    j = s.searchsorted(cuts[:-1], side="right") - 1
    assert j.min() >= 0 and np.max(cuts[1:] - s[j]) < 0.05
    d = np.diff(cuts)[:, None]
    r = z["rates"][j] * d
    B = np.empty((len(cuts), 3, 3))
    B[0] = np.eye(3)
    for k, M in enumerate(Rotation.from_rotvec(r).as_matrix()):
        B[k + 1] = B[k] @ M
    acc = (Rotation.from_matrix(B[:-1]) * Rotation.from_rotvec(0.5 * r)).apply(
        z["acc"][j]
    )

    def integ(x):
        return np.vstack((np.zeros(3), np.cumsum(x * d, axis=0)))

    v = integ(acc)
    p = integ((v[1:] + v[:-1]) * 0.5)
    ix = cuts.searchsorted(t[b:])
    C = np.full((len(t), 3, 3), np.nan)
    C[b:] = B[ix] @ z["T"][:3, :3]
    P = np.full((len(t), 3), np.nan)
    P[b:] = p[ix] + B[ix] @ z["lever"]
    F = np.diff(P, axis=0) / np.diff(t)[:, None]
    return C, F


def gravity(t, y):
    # Local robust regression of cumulative specific force minus observed velocity.
    u = t - t[-1]
    w = np.ones(len(t))
    for _ in range(4):
        w /= w.sum()
        h = u - w @ u
        g = (w * h) @ y / (w @ (h * h))
        e = norm(y - w @ y - h[:, None] * g)
        w = 1 / np.maximum(1, e / 0.12)
    return g


class Forecast:
    def __init__(self, z, winner):
        t = z["ts"] - z["ts"][0]
        self.dt = np.diff(z["ts"])
        self.mid = t[:-1] + self.dt / 2
        self.t = t
        self.C, self.F = inertial(z)
        self.V = -np.einsum("ijk,ik->ij", self.C[1:], winner) / self.dt[:, None]
        self.valid = np.isfinite(self.V[:, 0])

    def anchor(self, b, seconds=2.0):
        # b is the first visually hidden interval.
        j = np.arange(max(0, b - 6), b)
        j = j[self.valid[j]]
        if len(j) < 4:
            return None
        h = np.arange(self.mid[:b].searchsorted(self.t[b] - seconds), b)
        h = h[self.valid[h]]
        g = None
        if len(h) >= 8 and self.mid[h[-1]] - self.mid[h[0]] > 0.65:
            g = gravity(self.mid[h], self.F[h] - self.V[h])
        return j, g

    def trend(self, b):
        # Independent preceding 2s window, centres separated by 4s.
        a = self.anchor(b)
        if a is None or a[1] is None:
            return None
        e = self.t[:b].searchsorted(self.t[b] - 4.0, side="right") - 1
        old = None if e < 1 else self.anchor(e)
        if old is None or old[1] is None:
            return None
        return (a[1] - old[1]) / (self.t[b] - self.t[e]), self.t[b] - 1.0

    def consistent(self, b):
        # Two slopes from four disjoint windows. Shrink disagreements continuously.
        first = self.trend(b)
        e = self.t[:b].searchsorted(self.t[b] - 2.0, side="right") - 1
        other = None if e < 1 else self.trend(e)
        if first is None or other is None:
            return None
        r, q = first[0], other[0]
        w = max(0.0, 2 * (r @ q) / (r @ r + q @ q + 1e-14))
        return w * (r + q) / 2, first[1]

    def predict(self, b, i, anchor, trend=None):
        """Predictions in target camera axes, previous minus current, metres."""
        assert b <= i
        out = np.full((4, 3), np.nan)
        if anchor is None:
            return out
        j, g = anchor
        C = self.C[i + 1]
        cv = self.V[j]
        out[0] = np.median(cv @ C, axis=0)
        if g is not None:
            delta = self.F[i] - self.F[j] - (self.mid[i] - self.mid[j])[:, None] * g
            if trend is not None:
                rate, center = trend

                def moment(k):
                    return (self.mid[k] - center) ** 2 + self.dt[k] ** 2 / 12

                delta -= 0.5 * (moment(i) - moment(j))[:, None] * rate
            out[1] = np.median((cv + delta) @ C, axis=0)
            # Exact same corrected history through the boundary. Hold last mean velocity thereafter.
            end = (
                self.F[b - 1] - self.F[j] - (self.mid[b - 1] - self.mid[j])[:, None] * g
            )
            out[2] = np.median((cv + end) @ C, axis=0)
            out[3] = np.median((cv + 2 * end - delta) @ C, axis=0)
        return -self.dt[i] * out


def choose(x, eligible, h):
    if not np.isfinite(h).all():
        return -1
    ok = np.flatnonzero(eligible & (norm(x - h) <= max(0.04, 0.35 * norm(h))))
    return int(ok[0]) if len(ok) == 1 else -1
