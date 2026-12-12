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


def test_packet_broadcasts_membership_by_id_and_leaves_missing_tracks_neutral(monkeypatch):
    from tools.native_joint import packet_motion
    ids = np.arange(15)
    point = np.tile(ids, 3)
    frame = np.repeat([3, 4, 5], len(ids))
    xy = np.column_stack((point, frame)).astype(float)
    visible = ~((point == 1) & (frame == 5))

    def sample(_, uv):
        n = len(uv)
        return np.ones(n), np.ones(n), uv[:, 0] != 3

    def fit(pair, *_):
        return pair.source[:, 0] / 20, np.eye(4), True

    monkeypatch.setattr(packet_motion, "fit_groups", fit)
    w, split, n = packet_motion.packet_membership(
        point, frame, xy, visible, [400, 400, 320, 200], (640, 400), sample
    )
    assert split and n == 13
    np.testing.assert_allclose(w, np.where(np.isin(point, [1, 3]), 1., point / 20))
