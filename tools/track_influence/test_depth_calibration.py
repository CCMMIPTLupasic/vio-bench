import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from .depth_calibration import (
    DepthScatter,
    OnlineOffset,
    PacketCalibrator,
    residuals,
    solve_pair,
    z_sigma,
)


def case(b=1.1, t=(0.07, 0.08, -1.0), fixed=False):
    rng = np.random.default_rng(16)
    K = np.array([[520.0, 0, 320], [0, 520, 200], [0, 0, 1.0]])
    X = rng.uniform(-0.3, 0.3, (250, 2))
    A = X * 520 + K[:2, 2]
    d = np.full(250, 6.0) if fixed else rng.uniform(4.0, 15.0, 250)
    R = Rotation.from_rotvec([0.01, -0.02, 0.04]).as_matrix()
    Y = np.c_[X, np.ones(len(X))] @ R.T + np.outer(d / 64.0, t)
    B = 520 * (Y[:, :2] / Y[:, 2:]) + K[:2, 2]
    return A, B, d - b, K, R


def test_bias():
    for s in [-1, 0.0, 0.4, 1.3, 2.4]:
        q = case(b=s)
        for use in (False, True):
            b, h = solve_pair(*q, correct_rotation=use)
            assert abs(s - b) < 1.0e-5 and h > 0


def test_degenerate():
    assert solve_pair(*case(fixed=True)) is None
    assert solve_pair(*case(t=(0.0, 0.0, 0.0))) is None


def test_hold():
    u = OnlineOffset(minimum=2, horizon=2.0)
    assert u.update(2.0, [(1.0, 0.4)]) == 0
    assert u.update(3.0, [(1.2, 0.1)]) == 1.1
    assert u.update(6.0, [None]) == 1.1 and not u.history
    assert u.update(7.0, [(2.0, 0.1)]) == 1.1
    assert u.update(8.0, [(2.0, 0.1)]) == 2.0


def test_outlier():
    rng = np.random.default_rng(55)
    A, B, d, K, R = case()
    B += rng.normal(0, 0.15, B.shape)
    d += rng.normal(0, 0.12, d.shape)
    d[::9] += 7
    b, _ = solve_pair(A, B, d, K, R)
    assert abs(b - 1.1) < 0.25


def test_correct_only_after_support():
    A, B, d, K, R = case()
    rows = np.column_stack([np.zeros(len(A)), np.ones(len(A)), A, B, d / 64])
    raw = rows.copy()
    tracker = PacketCalibrator(K, model="stereo", fb=64.0)
    for i in range(4):
        corrected, b = tracker.update(rows, np.arange(3) + 2 * i, [R, None])
        assert abs(b - (1.1 if i == 3 else 0)) < 1.0e-5
    np.testing.assert_array_equal(rows, raw)
    np.testing.assert_allclose(corrected[:, 6], (d + 1.1) / 64.0, atol=1.0e-7)
    with pytest.raises(ValueError):
        tracker.update(rows, [6.0, 7.0, 8.0], [None, None])
    with pytest.raises(ValueError):
        tracker.update(rows, [8.0, 9.0, 10.0], [None, None], already_corrected=True)
    with pytest.raises(ValueError):
        PacketCalibrator(K, model="inverse", fb=64)
    with pytest.raises(ValueError):
        PacketCalibrator(K, model="stereo")
    with pytest.raises(ValueError):
        PacketCalibrator(K, model="unknown")


@pytest.mark.parametrize(
    "model,offset", [("z", 0.1), ("z", -0.1), ("inverse", 0.01), ("inverse", -0.01)]
)
def test_registered_depth_units(model, offset):
    A, B, d, K, R = case(b=0.0)
    observed = 1.0 / (64 / d - offset) if model == "z" else d / 64 - offset
    out = solve_pair(A, B, observed, K, R, model=model)
    assert out is not None
    assert abs(out[0] - offset) < 1.0e-5


def test_scale_gauge():
    A, B, d, K, R = case(b=0.0)
    assert abs(solve_pair(A, B, d / 1.1, K, R)[0]) < 1.0e-5


def test_scatter():
    g = np.random.default_rng(42)
    model = DepthScatter()
    for _ in range(30):
        z = g.uniform(0.5, 9.0, 500)
        errors = g.normal(size=len(z)) * np.sqrt(2) * np.hypot(0.006, z * z * 0.003)
        model.add(np.c_[z, errors])
    assert np.allclose(model.params, [0.006, 0.003], rtol=0.2)
    assert np.isclose(z_sigma(1.0, None), 0.05)
    A, B, d, K, R = case(b=0.0)
    rays = np.c_[(A - K[:2, 2]) / 520, np.ones(len(A))]
    Z2 = (rays @ R[2]) * 64 / d - 1.0
    assert np.max(abs(residuals(A, B, 64 / d, Z2, K)[:, 1])) < 1e-10


def test_rotation_does_not_read_future():
    A, B, d, K, R = case()
    t = np.arange(0.0, 2.0, 0.01)
    omega = np.zeros((len(t), 3))
    omega[t >= 0.4] = 10.0
    from .depth_calibration import relative_rotation

    np.testing.assert_allclose(
        relative_rotation(0.2, 0.4, t, omega, np.eye(4)), np.eye(3)
    )
    assert relative_rotation(0.0, 0.4, t[::10], omega[::10], np.eye(4)) is None
    c = PacketCalibrator(K, model="stereo", fb=64)
    rows = np.empty((0, 7))
    output, b = c.observe(rows, [0.0, 0.2, 0.4], t, omega, np.eye(4))
    assert output.shape == (0, 7) and b == 0.0


@pytest.mark.parametrize("slope", [-0.45, 0.0, 0.26])
def test_horizontal_field(slope):
    a, b, d, k, r = case()
    obs = d - slope * (a[:, 0] - 319.5) / 320.0
    est, info = solve_pair(a, b, obs, k, r, field_width=640)
    np.testing.assert_allclose(est, [1.1, slope], atol=1.0e-6)
    assert info > 1
    rows = np.column_stack([np.zeros(len(a)), np.ones(len(a)), a, b, obs / 64])
    adapter = PacketCalibrator(k, model="stereo", fb=64.0, field_width=640)
    for i in range(8):
        result, center = adapter.update(rows, np.arange(3) + i, [r, None])
        assert abs(adapter.slope.b - (slope if i == 7 else 0)) < 1.0e-6
    assert abs(center - 1.1) < 1.0e-6
    np.testing.assert_allclose(result[:, 6], (d + 1.1) / 64.0, atol=1.0e-7)


def test_horizontal_field_requires_spread_and_stereo():
    a, b, d, k, r = case()
    assert solve_pair(a, b, d, k, r, field_width=20000) is None
    with pytest.raises(ValueError):
        PacketCalibrator(k, model="z", field_width=640)
    with pytest.raises(ValueError):
        solve_pair(a, b, d, k, r, field_width=640, correct_rotation=True)
