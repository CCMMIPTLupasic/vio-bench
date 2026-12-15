import numpy as np
from scipy.spatial.transform import Rotation

from .trajectories import angle_error, errors, matches


def test_repeated_gt_keeps_closest_and_rejects_long_gaps():
    j, i = matches(np.array([1.0, 2.0, 3.0]), np.array([0.92, 0.98, 1.01, 2.1, 2.96]))
    assert list(j) == [0, 2] and list(i) == [2, 4]


def test_metric_scale_constant_with_nonzero_lever():
    t = np.arange(100) * 0.1
    xyz = np.column_stack((np.sin(t), np.cos(t), t * 0.1))
    R = Rotation.from_rotvec(np.column_stack((t * 0, t * 0, t)))
    p = np.column_stack((t, xyz, R.as_quat()))
    arm = np.array([0.17, 0.23, 0.09])
    q = Rotation.from_rotvec([0.14, 0.02, 0.1])
    gt = np.column_stack((t, q.apply(xyz + R.apply(arm)) + 3, (q * R).as_quat()))
    assert errors(p, gt, arm)["ape_m"] < 1e-10
    assert angle_error(p, gt) < 1e-10
    gt[:, 1:4] *= 1.5
    assert errors(p, gt, arm)["ape_m"] > 0.4
