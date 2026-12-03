"""Score TerraSentia camera positions against the archive's planar GPS reference."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from anchor_replay import rigid_rmse

ROOT = Path(__file__).resolve().parent / "results/other-lk"
# Assumed antenna position in the rectified left optical frame, in metres.
ANTENNA_IN_CAMERA = np.array([0.06, -0.01, -0.37])


def score(variant, times, original_xyz, corrected_xyz):
    """Return unit-scale SE(3) RMSEs in metres and the number of common GPS fixes.

    Positions are camera centres at archived pose timestamps (Unix seconds).
    Orientations are held at their original values. Both methods use exactly
    the same recorded GPS fixes in the supplied trajectory's time span.
    """
    key = variant.lower().removeprefix("terrasentia-")
    if key not in ("ct3", "lk"):
        raise ValueError(f"Unknown TerraSentia trajectory {variant!r}")
    poses = np.loadtxt(ROOT / f"terrasentia-{key}" / "traj_tum.txt")
    gps = np.loadtxt(ROOT / "terrasentia-ct3" / "matched_position_eval.txt")
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or len(times) < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("Pose timestamps must increase strictly")
    indices = np.searchsorted(poses[:, 0], times)
    right = np.minimum(indices, len(poses) - 1)
    left = np.maximum(0, indices - 1)
    indices = np.where(
        abs(times - poses[left, 0]) < abs(times - poses[right, 0]), left, right
    )
    if np.max(abs(poses[indices, 0] - times)) > 1e-6:
        raise ValueError(
            "Input trajectory timestamps do not match archived orientations"
        )
    gps = gps[(gps[:, 0] >= times[0]) & (gps[:, 0] <= times[-1])]
    arm_world = Rotation.from_quat(poses[indices, 4:8]).apply(ANTENNA_IN_CAMERA)

    def rmse(xyz):
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != arm_world.shape or not np.all(np.isfinite(xyz)):
            raise ValueError("Expected one finite 3D position per timestamp")
        antenna_at_fixes = np.column_stack(
            [
                np.interp(gps[:, 0], times, component)
                for component in (xyz + arm_world).T
            ]
        )
        return float(rigid_rmse(antenna_at_fixes, gps[:, 4:7]))

    return rmse(original_xyz), rmse(corrected_xyz), len(gps)
