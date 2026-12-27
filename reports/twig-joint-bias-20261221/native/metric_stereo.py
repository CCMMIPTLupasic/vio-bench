"""Stereo guard for a completed KLT triplet. All offsets are residuals in
pixels after applying the existing stereo calibration to inverse depths.
"""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from .stereo_fit import fit


def camera_rotation(start, end, stamps, rates, T):
    lo = np.searchsorted(stamps, start, side="right") - 1
    hi = np.searchsorted(stamps, end, side="left")
    if lo < 0 or end <= start or hi <= lo or end - stamps[hi - 1] > 0.05:
        return None
    dt = np.diff(np.r_[start, stamps[lo + 1 : hi], end])
    if dt.max() > 0.05 or not np.isfinite(rates[lo:hi]).all():
        return None
    extrinsic = T[:3, :3]
    R = extrinsic.T
    for inc in Rotation.from_rotvec(rates[lo:hi] * dt[:, None]).as_matrix():
        R = R @ inc
    return (R @ extrinsic).T


class History:
    """One vote per completed packet, supported by both track directions."""

    def __init__(self):
        self.items = deque()

    def update(self, t, samples, limit, band):
        while self.items and self.items[0][0] < t - 10.0:
            self.items.popleft()
        valid = np.isfinite(samples).all(1) & (samples[:, 1] >= 1.0) & (samples[:, 2] > 0.0)
        if valid[::2].any() and valid[1::2].any():
            self.items.append((t, *np.median(samples[valid, :3], axis=0)))
        if len(self.items) < 4:
            return 0.0, 0.0
        _, offset, info, sensitivity = np.asarray(self.items).T
        delta = np.median(offset)
        mad = 1.4826 * np.median(np.abs(offset - delta))
        # Correlated votes: this term is a guard, not a calibrated confidence interval.
        spread = max(mad, 1 / np.sqrt(np.median(info))) / np.sqrt(len(offset))
        response = np.clip(np.median(sensitivity), 0.0, 0.40)

        def correction(threshold):
            mag = max(0.0, abs(delta) - np.hypot(threshold, 2 * spread)) * response
            return float(-np.sign(delta) * min(limit, mag))

        return correction(band), correction(0.0)


class StereoGuard:
    """For rectified stereo only. Native RGB-D keeps the original window."""

    def __init__(self, fb, *, limit=0.20, band=0.30):
        if (
            not np.isfinite([fb, limit, band]).all()
            or fb <= 0
            or band < 0
            or not 0.1 <= limit <= 0.25
        ):
            raise ValueError("Invalid stereo parameters")
        self.fb, self.limit, self.band = float(fb), float(limit), float(band)
        self.prev = -np.inf
        self.turns = None
        self.all_points, self.large_motion = History(), History()

    def update(self, rows, clock, stamps, rates, T, K):
        if self.turns is not None:
            self.turns.clear()
            self.turns.extend([None, None])
        if len(clock) != 3 or not np.isfinite(clock).all():
            raise ValueError("Expected three finite camera timestamps")
        t = clock[-1]
        if not (clock[0] < clock[1] < t and t > self.prev):
            raise ValueError("Expected consecutive increasing triplets")
        if t - self.prev >= 1.0:
            self.all_points, self.large_motion = History(), History()
        self.prev = t
        if rows is None or not len(rows):
            return 0.0, 0.0
        rows = np.asarray(rows, float)
        if rows.ndim != 2 or rows.shape[1] != 7:
            raise ValueError("Expected directed packet correspondences with inverse depth")
        valid = np.isfinite(rows).all(1) & (rows[:, 6] > 0.0)
        if not valid.any():
            return 0.0, 0.0
        rows = rows[valid]
        est = np.full((2, 4, 7), np.nan)
        for i in (0, 1):
            R = camera_rotation(clock[i], clock[i + 1], stamps, rates, T)
            if R is None:
                continue
            rotations = []
            for direction, (a, b, rel) in enumerate(((i, i + 1, R), (i + 1, i, R.T))):
                v = rows[(rows[:, 0] == a) & (rows[:, 1] == b)]
                for j, minimum in enumerate((0.0, 6.0)):
                    recover = self.turns is not None and j == 0
                    val = fit(v[:, 2:4], v[:, 4:6], v[:, 6] * self.fb, K, rel,
                              parallax=minimum, rotation=recover)
                    if val is not None:
                        if recover:
                            val, delta = val
                            q = Rotation.from_rotvec(delta) * Rotation.from_matrix(rel)
                            rotations.append(q.inv() if direction == 0 else q)
                        est[j, 2 * i + direction] = val
            if len(rotations) == 2:
                # Both observations now represent the same body increment.
                first, second = rotations
                midpoint = first * Rotation.from_rotvec(
                    0.5 * (first.inv() * second).as_rotvec())
                camera = Rotation.from_matrix(T[:3, :3])
                self.turns[i] = camera * midpoint * camera.inv()
        u = self.all_points.update(t, est[0], self.limit, self.band)
        v = self.large_motion.update(t, est[1], self.limit, self.band)
        return tuple(
            float(np.sign(a) * min(abs(a), abs(b))) if a * b > 0 else 0.0 for a, b in zip(u, v)
        )


def supported(guarded, relaxed, bias, threshold, require_motion=False):
    if require_motion:
        if not np.isfinite(bias) or relaxed * bias <= 0.0:
            return 0.0
        return relaxed * bias**4 / (bias**4 + threshold**4)
    if not np.isfinite(bias) or relaxed * bias <= 0.0:
        return guarded
    weight = bias * bias / (bias * bias + threshold * threshold)
    return guarded + weight * (relaxed - guarded)
