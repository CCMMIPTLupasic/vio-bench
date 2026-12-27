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
