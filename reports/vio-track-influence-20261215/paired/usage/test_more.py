import numpy as np
from scipy.spatial.transform import Rotation
from path_parts import splice, split3
from stabilized import combine, refine
from validate_usage import paired

from tools.track_influence.core import project_jacobian


def test_conditional_translation_recovers_known_motion():
    rng = np.random.default_rng(42)
    X = rng.uniform([-1, -1, 3], [1, 1, 7], size=(80, 3))
    K = np.array([[300.0, 0, 200], [0, 300, 150], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec([0.01, 0.04, -0.03]).as_matrix()
    truth = np.array([0.02, 0.04, 0.05])
    uv, _ = project_jacobian(X @ T[:3, :3].T, truth, K)
    result = refine(
        X,
        uv,
        K,
        T,
        np.tile(np.array([[0.25, 0.04], [0.04, 0.05]]), (len(X), 1, 1)),
        np.ones(len(X)),
    )
    np.testing.assert_array_equal(result[:3, :3], T[:3, :3])
    np.testing.assert_allclose(result[:3, 3], truth, atol=1e-6)


def test_rotation_invariance_of_dual_stream():
    rng = np.random.default_rng(22)
    a = np.column_stack(
        [
            np.arange(30),
            rng.normal(size=(30, 3)),
            Rotation.random(30, random_state=8).as_quat(),
        ]
    )
    b = a.copy()
    R = Rotation.from_rotvec([0.1, -0.3, 1])
    b[:, 1:4] = R.apply(a[:, 1:4]) + [4.0, 5.0, 6.0]
    b[:, 4:8] = (R * Rotation.from_quat(a[:, 4:8])).as_quat()
    for mode in ("length", "body"):
        np.testing.assert_allclose(combine(a, b, mode), a, atol=1e-8)
    np.testing.assert_allclose(
        splice(a[:, 1:4], b[:, 1:4]), b[:, 1:4] - b[0, 1:4], atol=1e-8
    )
    parts = split3(
        a[:, 1:4],
        b[:, 1:4],
        Rotation.from_quat(a[:, 4:8]).as_matrix(),
        Rotation.from_quat(b[:, 4:8]).as_matrix(),
        a[:, 1:4],
    )
    for key in ("length", "attitude", "local_direction"):
        assert abs(parts[key]) < 1e-6


def test_block_inference_preserves_matched_effect():
    t = np.arange(80) * 2
    a = np.column_stack([t, t + 2, np.sin(t) ** 2])
    b = a.copy()
    b[:, 2] += 0.01
    result = paired(a, b)
    np.testing.assert_allclose(result["ci95_mm"], [10, 10])
