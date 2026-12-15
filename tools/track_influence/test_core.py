import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from .core import epipolar_error, project_jacobian, sensor_displacement, translation_fit


def scene():
    rng = np.random.default_rng(814)
    X = rng.uniform([-2, -1, 3], [2, 1, 8], (80, 3))
    K = np.array([[300., 0, 320.], [0, 310., 200.], [0, 0, 1.]])
    t = np.array([.15, -.03, .06])
    uv = project_jacobian(X, t, K)[0]
    return rng, X, K, t, uv


def test_translation_and_jacobian_on_independent_synthetic_geometry():
    _, X, K, t, uv = scene()
    result, _, _ = translation_fit(X, uv, K, np.zeros(3))
    np.testing.assert_allclose(result, t, atol=1.e-7)
    p, J = project_jacobian(X, t, K)
    for k in range(3):
        delta = np.eye(3)[k]*1.e-6
        numerical = (project_jacobian(X, t+delta, K)[0]-p)/1.e-6
        np.testing.assert_allclose(numerical, J[:, :, k], atol=2.e-5)


def test_pose_sensitivity_tracks_actual_refit_under_small_noise():
    rng, X, K, _, uv = scene()
    uv += rng.normal(0, .03, uv.shape)
    full, influence, _ = translation_fit(X, uv, K, np.zeros(3))
    actual = []
    for i in range(len(X)):
        w = np.ones(len(X)); w[i] = 0
        fit, _, _ = translation_fit(X, uv, K, full, w)
        actual.append(np.linalg.norm(fit-full))
    assert np.corrcoef(np.linalg.norm(influence, axis=1), actual)[0, 1] > .99


def test_epipolar_residual_is_independent_of_fitted_pose_or_depth():
    _, X, K, t, uv = scene()
    source = project_jacobian(X, np.zeros(3), K)[0]
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    inv = np.linalg.inv(K)
    F = inv.T @ tx @ inv
    np.testing.assert_allclose(epipolar_error(source, uv, F), 0, atol=1.e-12)
    line = np.column_stack((source, np.ones(len(source)))) @ F.T
    normal = line[:, :2]/np.linalg.norm(line[:, :2], axis=1)[:, None]
    np.testing.assert_allclose(epipolar_error(source, uv+normal*3, F), 3, atol=1.e-12)


def test_sensor_point_displacement_obeys_rigid_transform_and_lever_arm():
    R = Rotation.from_rotvec([.1, -.2, .3]).as_matrix()
    t = np.array([.1, .2, .3]); r = np.array([1., 0, .5])
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    expected = np.linalg.inv(T) @ np.r_[r, 1]
    assert abs(sensor_displacement(R, t, r)-np.linalg.norm(expected[:3]-r)) < 1.e-14


def test_missing_support_cannot_appear_as_zero_motion():
    _, X, K, _, uv = scene()
    with pytest.raises(ValueError):
        translation_fit(X, uv, K, np.zeros(3), np.zeros(len(X)))
