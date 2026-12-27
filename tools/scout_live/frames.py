"""Explicit rigid-transform convention: T_a_b maps coordinates from b to a."""

import numpy as np


def _rigid(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
            not np.allclose(matrix[3], [0, 0, 0, 1], atol=1.e-8, rtol=0)):
        raise ValueError("Finite homogeneous transform required")
    R = matrix[:3, :3]
    if (not np.allclose(R.T @ R, np.eye(3), atol=1.e-6, rtol=0) or
            not np.isclose(np.linalg.det(R), 1., atol=1.e-6, rtol=0)):
        raise ValueError("Proper rotation required")
    return matrix


def imu_pose_to_base(T_odom_imu, T_base_imu):
    """Pose of base_link including the calibrated IMU lever arm and rotation.

    The caller must supply measured calibration. No identity calibration,
    flattened Z or quaternion conversion is invented here.
    """
    pose, extrinsic = _rigid(T_odom_imu), _rigid(T_base_imu)
    inverse = np.eye(4)
    inverse[:3, :3] = extrinsic[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ extrinsic[:3, 3]
    return pose @ inverse
