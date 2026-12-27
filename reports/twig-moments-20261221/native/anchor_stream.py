"""Publish current graph poses using a transform estimated at a settled keyframe."""
import numpy as np
from scipy.spatial.transform import Rotation


class Anchor:
    """Map new graph poses into the corrected frame without revising old outputs."""

    def __init__(self):
        self.rotation, self.offset = Rotation.identity(), np.zeros(3)
        self.time = -np.inf
        self.scale = None

    def update(self, original, corrected):
        if original[0] != corrected[0] or original[0] <= self.time:
            raise ValueError("Expected matched, increasing anchor timestamps")
        if self.scale is not None:
            self.scale.update(original[0], original[1:4], corrected[1:4])
        self.time = original[0]
        self.rotation = Rotation.from_quat(corrected[4:])*Rotation.from_quat(original[4:]).inv()
        self.offset = corrected[1:4]-self.rotation.apply(original[1:4])

    def apply(self, rows):
        if not len(rows):
            return rows
        if rows[0, 0] < self.time:
            raise ValueError("Cannot propagate a future anchor into the past")
        out = rows.copy()
        out[:, 1:4] = self.rotation.apply(rows[:, 1:4])+self.offset
        out[:, 4:] = (self.rotation*Rotation.from_quat(rows[:, 4:])).as_quat()
        return out if self.scale is None else self.scale.apply(out)
