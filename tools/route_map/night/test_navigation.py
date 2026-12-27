"""Small deterministic tests without datasets, GPU or network."""

from threading import Event

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tools.route_map.night.dual import Navigation
from tools.route_map.night.growing import Growing
from tools.route_map.night.heading import Config, PoseFeedback
from tools.route_map.night.lowcrop import estimate
from tools.route_map.night.recovery import Reacquire
from tools.route_map.night.restart import Restart, transform
from tools.route_map.night.steer import RowDirection, apply, batch
from tools.route_map.night.weather import FINAL

K = np.array([[200.0, 0, 80], [0, 200.0, 60], [0, 0, 1.0]])


def pose(t, angle=0):
    return np.r_[
        t, 0.0, 0.0, t, Rotation.from_euler("y", angle, degrees=True).as_quat()
    ]


def obs(x):
    return np.r_[0.0, 0.0, x, 35, 0.6, 80.0, 0.3, 3, 1, 0.1]


F = np.array([0.0, 0.4, 0.51, 0.0, 0.2, 400.0])


def test_reset_in_arbitrary_frame_and_no_guesses_before_confirmation():
    r = Rotation.from_rotvec([0.56, -0.88, 1.3])
    b = np.array([44.0, -211.0, 12.0])
    s = Restart()
    for i in range(8):
        x = pose(i, i * 5)
        y = transform(x, r, b)
        s.push(x, obs(y), i)
        a = s.step(x)
        if i < 2:
            assert a is None
        else:
            np.testing.assert_allclose(a[:4], y[:4], atol=1e-10)
            assert abs(a[4:] @ y[4:]) == pytest.approx(1.0)


def test_disagreement_and_duplicate_images_cannot_force_lock():
    s = Restart()
    for i in range(5):
        x = pose(i)
        z = obs(x)
        z[3] = 3 * i
        s.push(x, z, i)
        assert s.step(x) is None
    with pytest.raises(ValueError):
        s.push(x, z, i)
    with pytest.raises(ValueError):
        s.push(pose(9), z, 9)


def test_stale_map_is_rejected():
    s = Restart()
    for i in range(8):
        x = pose(i)
        s.push(x, obs(x), i + 2.01)
        assert s.step(pose(i + 2.01)) is None


def test_turn_symmetry_and_steering_unwrap():
    a = RowDirection(FINAL)
    a.direction = 0.0
    a.spacing = 0.51
    a.angle = np.deg2rad(89)
    a.target = a.angle
    for i in range(5):
        a.observe(pose(i, -92), F)
    assert 89 < np.degrees(a.target) < 94
    a = RowDirection(FINAL)
    for i in range(20):
        a.step(pose(i, 180 * (i >= 10)), F)
    assert a.updates == 0


def test_reacquisition_needs_time_distance_and_consensus():
    s = Reacquire()
    for i in range(8):
        s.step(pose(i), F)
    assert s.direction is not None
    for i in [13, 14, 15, 16]:
        s.step(pose(i, 30), F)
    assert s.updates == 0
    s.step(pose(17, 30), F)
    assert len(s.recoveries) == 1 and s.angle == 0
    y = s.step(pose(18, 30))
    assert np.degrees(s.angle) == pytest.approx(-4)
    assert np.linalg.norm(y[1:4] - pose(17)[1:4]) == pytest.approx(1)


def test_only_future_displacements_change():
    tr = np.stack([pose(i / 2, 0 if i < 20 else 6) for i in range(60)])
    ids = np.arange(0, 60, 2)
    z = np.tile(F, (len(ids), 1))
    a, d = apply(tr, ids, z, FINAL)
    b, q = batch(tr, ids, z, FINAL)
    np.testing.assert_allclose(a, b, atol=1e-10)
    np.testing.assert_allclose(d, q, atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(np.diff(a[:, 1:4], axis=0), axis=1), 0.5)
    np.testing.assert_allclose(a[:23], tr[:23])
    assert np.max(abs(a[:, 1])) > 0.5
    k, _ = apply(tr[:40], ids[:20], z[:20], FINAL)
    np.testing.assert_array_equal(k, a[:40])


def test_map_gate_uses_applied_orientation():
    for relative in (False, True):
        s = PoseFeedback(Config(relative_gate=relative))
        s.att[1] = np.radians(9.0)
        for t in range(3):
            s.push(pose(t), obs(pose(t, 12)), t)
        assert s.nr == int(relative)


def test_no_depth_no_correction():
    with Navigation(K, np.eye(4)) as nav:
        for i in range(5):
            np.testing.assert_array_equal(nav.update(pose(i)), pose(i))
        with pytest.raises(ValueError):
            nav.update(pose(4))
        with pytest.raises(ValueError):
            nav.update(pose(6), inv_depth=np.zeros((4, 4), "H"))
        with pytest.raises(ValueError):
            nav.update(pose(6), lookup=True)
    with pytest.raises(RuntimeError):
        nav.update(pose(7))


def test_no_backlog_and_input_copied():
    gate = Event()

    class Block:
        def locate(self, gray, seed):
            assert gate.wait(5)
            assert not gray.any()

    with Navigation(K, np.eye(4), Block()) as nav:
        a = np.zeros((50, 50), "B")
        nav.update(pose(0), a, lookup=True)
        a[:] = 255
        nav.update(pose(1), a, lookup=True)
        assert nav.skipped == 1 and nav.submitted == 1
        gate.set()
        nav.future.result(timeout=3)
        nav.update(pose(4))
        assert nav.stale == 1 and nav.mode is None


def test_period_and_direction_from_synthetic_cloud():
    x, y = np.meshgrid(np.arange(-2, 2, 0.04), np.arange(0.1, 6, 0.04))
    a = np.deg2rad(12)
    z = np.cos(2 * np.pi * (x * np.cos(a) - y * np.sin(a)) / 0.52)
    p = np.c_[x.ravel(), np.ones(x.size), y.ravel()]
    f = estimate(p, z.ravel(), np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]))
    assert np.degrees(f[0]) == pytest.approx(12, abs=1.5)
    assert f[2] == pytest.approx(0.52, abs=0.02)


def test_growing_map_requires_delay_and_distance_and_has_memory_bound():
    model = Growing(K, np.eye(4), "stereo", block=2, keep=2)
    a = np.random.default_rng(42).integers(0, 255, (120, 160), dtype="B")
    d = np.full(a[::3, ::3].shape, 2000, "H")
    for t, dist in [(0, 0), (1, 1), (3, 7), (4, 8), (20, 9), (21, 10)]:
        model.locate(a, t, pose(t), d, dist)
    assert [v[2] for v in model.stats] == [0, 0, 0, 0, 2, 2]
    assert len(model.chunks) == 2
    with pytest.raises(ValueError):
        model.locate(a, 0, pose(21), d, 20)
