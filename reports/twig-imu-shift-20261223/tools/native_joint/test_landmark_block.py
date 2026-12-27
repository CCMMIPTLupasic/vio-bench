import numpy as np
from scipy.spatial.transform import Rotation
from .landmark_block import eliminate, solve
from .short_window import Pair


def test_landmark_schur_matches_dense_solution():
    rng = np.random.default_rng(42)
    a, b = 9, 5
    L = np.tile(np.eye(3) * 10.0, (b, 1, 1))
    cross = rng.normal(size=(b, a, 3))
    H = np.eye(a) * 30.0
    g = rng.normal(size=a)
    h = rng.normal(size=(b, 3))
    R, rhs, t, V = eliminate(H, g, L, h, cross, 0.0)
    dx = np.linalg.solve(R, rhs)
    C = cross.transpose(1, 0, 2).reshape(a, -1)
    dense = np.block([[H, C], [C.T, 10.0 * np.eye(3 * b)]])
    truth = np.linalg.solve(dense, np.r_[g, h.ravel()])
    np.testing.assert_allclose(np.r_[dx, (t - V @ dx).ravel()], truth)


def test_late_metric_depth_and_joint_gyro():
    rng = np.random.default_rng(807)
    K = np.array([[140.0, 0.0, 100.0], [0.0, 140.0, 65.0], [0.0, 0.0, 1.0]])
    X = rng.uniform([-2.0, -1.0, 4.0], [2.0, 1.0, 6.0], size=(90, 3))
    # A true body rotation and known translation in three consecutive frames.
    wz = 0.025
    bias_z = 0.006
    R = Rotation.from_rotvec([0.0, 0.0, -wz]).as_matrix()
    poses = [np.eye(4)]
    d = np.eye(4)
    d[:3, :3], d[:3, 3] = R, [0.08, 0.0, 0.0]
    for _ in range(3):
        poses.append(d @ poses[-1])
    tracks, maps, pairs = [], [], []

    def sample(rho, precision, uv):
        x, y = np.rint(uv).astype(int).T
        p = precision[y, x]
        return rho[y, x], p, p > 0

    for i, T in enumerate(poses):
        Y = X @ T[:3, :3].T + T[:3, 3]
        uv = Y[:, :2] / Y[:, 2, None] * 140.0 + K[:2, 2]
        tracks.append(uv)
        x, y = np.rint(uv).astype(int).T
        rho, p = np.zeros((130, 200)), np.zeros((130, 200))
        ids = np.arange(len(X)) if i else np.arange(0, len(X), 2)
        rho[y[ids], x[ids]], p[y[ids], x[ids]] = 1 / Y[ids, 2], 1e7
        maps.append((rho, p))
        if i:
            prev = X @ poses[i - 1][:3, :3].T + poses[i - 1][:3, 3]
            pairs.append(
                Pair(
                    tracks[-2],
                    uv,
                    1 / prev[:, 2],
                    np.full(len(X), 1e7),
                    np.array([[0.0, 0.0, wz + bias_z]]),
                    np.ones(1),
                    0.001,
                )
            )
    T, b, c, stats = solve(
        pairs,
        np.asarray(tracks),
        np.ones((4, len(X)), bool),
        np.zeros(len(X)),
        maps,
        K,
        np.eye(3),
        np.zeros(3),
        np.eye(3) * 0.1,
        sample,
        True,
    )
    np.testing.assert_allclose(T[-1], poses[-1], atol=0.006)
    np.testing.assert_allclose(b, [0.0, 0.0, bias_z], atol=0.002)
    assert (
        stats["observations"] > stats["landmarks"] and np.linalg.eigvalsh(c).min() > 0
    )


def test_joint_image_derivative_on_mixed_metric_and_pixel_rows():
    from .landmark_block import Observations, image_factor
    from .short_window import transform_left
    from .uncertainty import conditional_whitener

    K = np.array([[180.0, 0.0, 95.0], [0.0, 172.0, 56.0], [0.0, 0.0, 1.0]])
    points = np.array([[-0.7, 0.3, 4.0], [0.2, -0.4, 6.0], [0.5, 0.2, 3.0]])
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec([0.08, 0.01, -0.04]).as_matrix()
    T[:3, 3] = [0.1, -0.03, 0.04]
    cov = np.tile([[1.0, 0.2], [0.2, 1.3]], (3, 1, 1))
    precision = np.array([6e3, 0.0, 1e4])
    W = conditional_whitener(cov, np.tile([0.02, -0.01], (3, 1)), precision)
    obs = Observations(
        np.arange(3),
        np.array([[70.0, 62.0], [101.0, 32.0], [129.0, 57.0]]),
        np.array([0.22, 0.0, 0.34]),
        W,
        2 + (precision > 0),
    )
    _, r, A, B = image_factor(T, points, obs, K, True)
    twist = np.array([0.3, -0.4, 0.2, 0.04, 0.05, -0.2])
    displacement = np.arange(9).reshape(3, 3) * 0.03
    grad = np.sum(r * (A @ twist + np.einsum("nij,nj->ni", B, displacement)))

    def energy(step):
        return image_factor(
            transform_left(T, step * twist), points + step * displacement, obs, K, False
        )

    np.testing.assert_allclose((energy(1e-6) - energy(-1e-6)) / 2e-6, grad, rtol=1e-7)


def test_detector_segments_respect_actual_acquisition_and_keep_measured_pixels():
    from .landmark_block import detector_segment

    q = np.array([-1, 1, 3, 6])
    tracks = np.ones((5, 4, 2))
    visible = np.ones((5, 4), bool)
    visible[2, 1] = False
    origins = np.arange(8).reshape(4, 2)
    uv, keep = detector_segment(tracks, visible, q, origins)
    np.testing.assert_array_equal(np.where(keep[:, 0])[0], [0, 1])
    np.testing.assert_array_equal(np.where(keep[:, 1])[0], [1, 3])
    np.testing.assert_array_equal(np.where(keep[:, 2])[0], [3, 4])
    assert not keep[:, 3].any()
    np.testing.assert_array_equal(uv[1, 1], origins[1])
    assert np.all(tracks == 1)
