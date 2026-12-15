import numpy as np
from scipy.spatial.transform import Rotation

from tools.native_joint.revisions import canonical_observations

from .compare_scores import fit_predict
from .core import project_jacobian
from .paired import damage, estimate, spread


def test_covariance_matches_native_with_visibility():
    rng = np.random.default_rng(42)
    tr = rng.normal(size=(3, 50, 2))
    vis = rng.random((3, 50)) > 0.3
    obs = canonical_observations(
        np.zeros(150, int),
        np.full(150, 4),
        np.tile(np.arange(50), 3),
        tr.reshape(-1, 2),
        np.repeat(vis.reshape(-1, 1), 2, axis=1),
        np.repeat([5, 7, 9], 50),
        available_prediction=9,
    )
    np.testing.assert_allclose(spread(tr, vis) + np.eye(2), obs.covariance_px2)


def test_persistent_corruption_cannot_be_seen_in_revisions():
    rng = np.random.default_rng(12)
    tr = rng.normal(size=(3, 12, 2))
    vis = np.ones((3, 12), bool)
    directions = np.tile([1.0, 0.0], (12, 1))
    stable = damage(tr, directions, 6, 10, "persistent")
    transient = damage(tr, directions, 6, 10, "transient")
    np.testing.assert_allclose(stable[-1], transient[-1])
    np.testing.assert_allclose(spread(stable, vis), spread(tr, vis), atol=1.0e-12)
    assert spread(transient, vis)[:6, 0, 0].mean() > 10
    np.testing.assert_array_equal(stable[:, 6:], tr[:, 6:])


def test_se3_solver_recovers_projected_motion():
    rng = np.random.default_rng(20)
    X = rng.uniform([-1, -1, 3], [1, 1, 7], size=(80, 3))
    K = np.array([[300.0, 0, 200], [0, 300, 150], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec([0.01, 0.04, -0.03]).as_matrix()
    T[:3, 3] = [0.02, 0.04, 0.05]
    uv, _ = project_jacobian(X @ T[:3, :3].T, T[:3, 3], K)
    for robust in (True, False):
        pose = estimate(X, uv, K, np.eye(4), np.zeros((80, 2, 2)), np.ones(80), robust)
        np.testing.assert_allclose(pose, T, atol=1.0e-6)


def test_logistic_out_of_fold_ignores_test_labels():
    rng = np.random.default_rng(25)
    features = rng.normal(size=(500, 2))
    test = np.arange(500) < 50
    y = features[:, 0] > 0.4
    first = fit_predict(~test, test, features, y)
    y[test] = ~y[test]
    np.testing.assert_array_equal(first, fit_predict(~test, test, features, y))
