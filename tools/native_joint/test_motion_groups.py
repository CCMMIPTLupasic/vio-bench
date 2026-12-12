import numpy as np
from .short_window import Pair
from .motion_groups import fit_groups


def test_motion_selection_by_spatial_coverage():
    K = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 200.0], [0.0, 0.0, 1.0]])
    rng = np.random.default_rng(2)
    uv = np.vstack(
        (
            rng.uniform([30, 30], [610, 370], (135, 2)),
            rng.uniform([240, 280], [430, 365], (110, 2)),
        )
    )
    z = np.r_[rng.uniform(6.0, 12.0, 135), rng.uniform(2.0, 3.0, 110)]
    X = np.column_stack(((uv - K[:2, 2]) / 400.0, np.ones(len(z)))) * z[:, None]
    t = np.array([0.22, 0.04, -0.3])
    Y = X.copy()
    Y[:135] += t
    obs = Y[:, :2] / Y[:, 2, None] * 400.0 + K[:2, 2] + rng.normal(0, 0.15, (len(z), 2))
    pair = Pair(
        uv, obs, 1 / z, np.ones(len(z)) * 1e5, np.zeros((1, 3)), np.ones(1), 0.01
    )
    p, seed, split = fit_groups(pair, K, 640, 400)
    assert split and np.median(p[:135]) > 0.94 and np.median(p[135:]) < 0.1
    np.testing.assert_allclose(seed[:3, 3], t, atol=0.025)
