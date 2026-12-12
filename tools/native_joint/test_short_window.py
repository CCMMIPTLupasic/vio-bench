import numpy as np
from scipy.spatial.transform import Rotation
from tools.native_joint.short_window import (
    Pair,
    gyro_measurement,
    metric_points,
    pixel_linearization,
    project,
    solve_block,
    transform_left,
)


def simulated():
    rng = np.random.default_rng(42)
    K = np.array([[400.0, 0.0, 300.0], [0.0, 420.0, 210.0], [0.0, 0.0, 1.0]])
    pairs = []
    Ts = []
    bias = np.array([0.008, -0.006, 0.012])
    Rbc = Rotation.from_rotvec([0.1, 0.2, -0.25]).as_matrix()
    for i in range(5):
        uv = rng.uniform([100, 50], [500, 350], (100, 2))
        rho = rng.uniform(0.15, 0.55, 100)
        pair = Pair(
            uv,
            np.zeros_like(uv),
            rho,
            np.full(100, 1e5),
            rng.normal(0, 0.1, (10, 3)) + bias,
            np.full(10, 0.02),
            0.001,
        )
        T = np.eye(4)
        T[:3, :3] = gyro_measurement(pair, bias, Rbc)
        T[:3, 3] = [0.02, 0.06, 0.10]
        pair.target = project(
            np.einsum("ij,nj->ni", T[:3, :3], metric_points(pair, K)) + T[:3, 3], K
        )
        Ts.append(T)
        pairs.append(pair)
    return K, Rbc, pairs, Ts, bias


def test_frozen_whitened_pixel_jacobian_matches_left_retraction():
    K, _, pairs, Ts, _ = simulated()
    T = Ts[0]
    pair = pairs[0]
    _, J, L = pixel_linearization(pair, T, K)
    for k, d in enumerate(np.eye(6) * 1e-6):

        def measure(step):
            moved = transform_left(T, step)
            return project(
                np.einsum("ij,nj->ni", moved[:3, :3], metric_points(pair, K))
                + moved[:3, 3],
                K,
            )

        finite = np.linalg.solve(L, ((measure(d) - measure(-d)) / (2e-6))[:, :, None])[
            :, :, 0
        ]
        np.testing.assert_allclose(finite, J[:, :, k], atol=2e-7)


def test_shared_bias_recovered_from_distinct_raw_intervals():
    K, Rbc, pairs, truth, bias = simulated()
    poses, estimate, stats = solve_block(pairs, K, Rbc, np.zeros(3), np.eye(3) * 0.1**2)
    np.testing.assert_allclose(estimate, bias, atol=0.0002)
    np.testing.assert_allclose(poses, truth, atol=0.0001)
    assert stats["accepted"] > 0


def test_ransac_seed_must_also_project_tracks_outside_its_inlier_set(monkeypatch):
    import cv2
    from tools.native_joint.short_window import initial_pose

    K, _, pairs, _, _ = simulated()
    monkeypatch.setattr(
        cv2,
        "solvePnPRefineLM",
        lambda *args: (np.zeros((3, 1)), np.array([[0.0], [0.0], [-50.0]])),
    )
    pose, valid = initial_pose(pairs[0], K)
    assert not valid
    np.testing.assert_equal(pose, np.eye(4))


def test_bias_marginal_matches_dense_joint_covariance_and_removes_pose_information():
    from tools.native_joint.short_window import (
        gyro_jacobians,
        conditional_bias_covariance,
    )

    K, Rbc, pairs, poses, bias = simulated()
    prior = np.eye(3) * 0.1**2
    H = np.zeros((6 * len(pairs) + 3,) * 2)
    H[-3:, -3:] = np.linalg.inv(prior)
    for i, (pair, pose) in enumerate(zip(pairs, poses)):
        _, J, _ = pixel_linearization(pair, pose, K)
        _, A, B = gyro_jacobians(pair, pose, bias, Rbc)
        s = slice(6 * i, 6 * i + 6)
        H[s, s] = 1.5 * np.einsum("nij,nik->jk", J, J) + A.T @ A
        H[s, -3:] = A.T @ B
        H[-3:, s] = B.T @ A
        H[-3:, -3:] += B.T @ B
    P = conditional_bias_covariance(pairs, poses, bias, Rbc, K, prior)
    np.testing.assert_allclose(P, np.linalg.inv(H)[-3:, -3:], rtol=1.0e-9)
    assert np.all(np.linalg.eigvalsh(P) > 0)


def test_three_metric_tracks_constrain_translation_with_gyro():
    K, Rbc, pairs, truth, bias = simulated()
    p = pairs[0]
    p.source = p.source[:3]
    p.target = p.target[:3]
    p.rho = p.rho[:3]
    p.precision = p.precision[:3]
    result, _, _ = solve_block([p], K, Rbc, bias, np.eye(3) * 1.0e-8)
    np.testing.assert_allclose(result[0], truth[0], atol=1.0e-5)


def test_target_depth_reverses_camera_increment_with_same_physical_bias():
    _, Rbc, pairs, _, bias = simulated()
    pair = pairs[0]
    forward = gyro_measurement(pair, bias, Rbc)
    pair.backward = True
    np.testing.assert_allclose(
        gyro_measurement(pair, bias, Rbc), forward.T, atol=1.0e-12
    )


def test_two_endpoint_depth_missing_rows_and_frozen_projection_derivative():
    from tools.native_joint.paired_depth import observations

    K, _, pairs, Ts, _ = simulated()
    p = pairs[0]
    T = Ts[0]
    X = metric_points(p, K)
    Y = np.einsum("ij,nj->ni", T[:3, :3], X) + T[:3, 3]
    before = pixel_linearization(p, T, K)
    p.target_rho = 1 / Y[:, 2]
    p.target_precision = np.full(len(X), 1.0e4)
    p.target_precision[::2] = 0.0
    p.source_gradient = np.zeros((len(X), 2))
    p.source_extra = np.zeros(len(X))
    p.target_gradient = np.full((len(X), 2), 0.003)
    p.target_extra = np.zeros(len(X))
    r, J, L = pixel_linearization(p, T, K)
    np.testing.assert_allclose(r, 0.0, atol=1.0e-10)
    np.testing.assert_allclose(J[::2, :2], before[1][::2])
    np.testing.assert_array_equal(J[::2, 2], 0.0)
    for k, d in enumerate(np.eye(6) * 1.0e-6):

        def measure(step):
            moved = transform_left(T, step)
            return observations(
                p, np.einsum("ij,nj->ni", moved[:3, :3], X) + moved[:3, 3], K
            )

        numerical = np.linalg.solve(
            L, ((measure(d) - measure(-d)) / (2.0e-6))[:, :, None]
        )[:, :, 0]
        np.testing.assert_allclose(numerical, J[:, :, k], atol=2.0e-7)


def test_xy_factor_uses_imu_axes_and_canonical_time_direction():
    from dataclasses import replace
    from .short_window import Pair, gyro_residual, gyro_jacobians

    C = Rotation.from_rotvec([0.8, -1.1, 0.2]).as_matrix()
    measured = Rotation.from_rotvec([0.1, 0.04, -0.15]).as_matrix()
    pair = Pair(
        None,
        None,
        None,
        None,
        np.zeros((2, 3)),
        np.array([0.01, 0.01]),
        0.4,
        gyro_xy_only=True,
    )
    for axis in np.eye(3):
        camera = Rotation.from_rotvec(C.T @ axis * 0.2).as_matrix() @ measured
        expected = axis[:2] * 0.5
        np.testing.assert_allclose(
            gyro_residual(pair, camera, measured, C), expected, atol=1e-14
        )
        np.testing.assert_allclose(
            gyro_residual(replace(pair, backward=True), camera.T, measured.T, C),
            expected,
            atol=1e-14,
        )
    e, J, B = gyro_jacobians(pair, np.eye(4), np.zeros(3), C)
    assert e.shape == (2,) and J.shape == (2, 6) and B.shape == (2, 3)
    np.testing.assert_allclose(B[:, 2], 0, atol=1e-9)
