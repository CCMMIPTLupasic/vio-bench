"""Refine a saved IMU trajectory along the displacement supported by a second motion fit."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .motion_groups import fit_groups
from .short_window import metric_points, pixel_linearization, project


def translation_at_rotation(pair, K, rotation, weights):
    """Fit translation to the measured rays with a fixed relative camera rotation."""
    rotated = metric_points(pair, K) @ rotation.T
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[2, 3] = max(0.0, 0.011 - rotated[:, 2].min())
    for _ in range(8):
        residual, jac, L = pixel_linearization(pair, pose, K)
        jac = jac[:, :, :3]
        squared = (residual ** 2).sum(1)
        w = weights * 6.0 / (4.0 + squared)
        H = np.einsum("n,nij,nik->jk", w, jac, jac)
        rhs = -np.einsum("n,nij,ni->j", w, jac, residual)
        step = np.linalg.solve(H + (1e-8 + 1e-9 * np.trace(H)) * np.eye(3), rhs)
        if np.linalg.norm(step) < 1e-8:
            break
        before = weights @ np.log1p(squared / 4.0)
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
            moved = rotated + pose[:3, 3] + alpha * step
            if (moved[:, 2] <= 0.01).any():
                continue
            error = project(moved, K) - pair.target
            white = np.linalg.solve(L, error[:, :, None])[:, :, 0]
            if weights @ np.log1p((white ** 2).sum(1) / 4.0) <= before:
                pose[:3, 3] += alpha * step
                break
        else:
            break
    return pose[:3, 3]


def projected_change(native, full, selected):
    direction = selected - full
    squared = direction @ direction
    if squared <= 1e-16:
        return np.zeros(3)
    gain = np.clip((selected - native) @ direction / squared, 0.0, 1.0)
    return gain * direction


class NativeTranslation:
    def __init__(self, trajectory, body_from_camera):
        self.native = np.asarray(trajectory, dtype=float)
        if (
            self.native.ndim != 2
            or self.native.shape[1] != 8
            or len(self.native) < 2
            or not np.isfinite(self.native).all()
        ):
            raise ValueError("A finite TUM body trajectory with at least two poses is required")
        self.clock = self.native[:, 0]
        if not np.all(np.diff(self.clock) > 0):
            raise ValueError("Native pose timestamps must increase strictly")
        self.rotation = Slerp(self.clock, Rotation.from_quat(self.native[:, 4:8]))
        self.body_from_camera = body_from_camera
        self.times = []
        self.offsets = []
        self.splits = 0

    def observe(self, a, b, pair, K, width, height):
        tol = 2e-6
        if a < self.clock[0] - tol or b > self.clock[-1] + tol:
            return
        if not self.times:
            self.times.append(a)
            self.offsets.append(np.zeros(3))
        if abs(self.times[-1] - a) > tol or b <= a:
            raise ValueError("Native translation refinement needs consecutive camera transitions")
        weights, _, split = fit_groups(pair, K, width, height)
        change = np.zeros(3)
        if split:
            self.splits += 1
            query = np.clip([a, b], self.clock[0], self.clock[-1])
            body = self.rotation(query).as_matrix()
            camera = body @ self.body_from_camera[:3, :3]
            pos = np.column_stack(
                [np.interp(query, self.clock, v) for v in self.native[:, 1:4].T]
            )
            centers = pos + body @ self.body_from_camera[:3, 3]
            relative = camera[1].T @ camera[0]
            to_world = -camera[1]
            if pair.backward:
                relative = relative.T
                to_world = camera[0]
            full = to_world @ translation_at_rotation(
                pair, K, relative, np.ones(len(weights))
            )
            selected = to_world @ translation_at_rotation(pair, K, relative, weights)
            change = projected_change(centers[1] - centers[0], full, selected)
        self.times.append(b)
        self.offsets.append(self.offsets[-1] + change)

    def trajectory(self):
        if len(self.times) < 2:
            raise ValueError("No complete camera transition overlaps the native pose clock")
        out = self.native.copy()
        for i, correction in enumerate(np.array(self.offsets).T):
            out[:, i + 1] += np.interp(self.clock, self.times, correction)
        return out
