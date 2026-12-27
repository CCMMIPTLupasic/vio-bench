"""Numerical checks for the optional causal tilt correction."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from .gyro_tilt import GyroTilt
from .run_online import parameters, stream_tuning
from .streaming import StreamTuning, PoseStream


def pose(t):
    return np.array([t, t, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])


def sample(state, t, rv=(0, 0, 0), valid=True):
    return state.advance(
        pose(t), Rotation.from_rotvec(rv).as_quat(), valid, np.array([0.0, 0.0, 1.0])
    )


def test_pitch_direction_length_and_immutable_prefix():
    f = GyroTilt()
    start = sample(f, 0)
    first = sample(f, 0.1, (0, 0.02, 0))
    assert 0 < first[5] < 0.01 and first[3] < 0
    assert np.linalg.norm(first[1:4]) == pytest.approx(0.1)
    snapshot = first.copy()
    nxt = sample(f, 0.2, (0, 0.02, 0))
    assert np.linalg.norm(first[1:4] - nxt[1:4]) == pytest.approx(0.1)
    assert 0 < nxt[5] < first[5]
    np.testing.assert_array_equal(start, pose(0))
    np.testing.assert_array_equal(first, snapshot)
    with pytest.raises(ValueError):
        sample(f, 0.2)


def test_yaw_only_and_missing_gyro():
    f = GyroTilt()
    sample(f, 0)
    np.testing.assert_allclose(sample(f, 0.1, (0, 0, 0.2)), pose(0.1))
    np.testing.assert_allclose(sample(f, 0.2, (0.1, 0.1, 0), False), pose(0.2))
    np.testing.assert_allclose(sample(f, 0.3, (0.2, 0.1, 0)), pose(0.3))
    np.testing.assert_allclose(sample(f, 2.0, (0.7, 0, 0)), pose(2.0))


def test_speed_and_bound():
    slow = GyroTilt()
    fast = GyroTilt()
    for f in (slow, fast):
        sample(f, 0)
    sample(slow, 0.1, (1.0, 0.0, 0.0))
    fast.advance(
        pose(0.1) * [1, 10, 1, 1, 1, 1, 1, 1],
        Rotation.from_rotvec([1.0, 0.0, 0.0]).as_quat(),
        True,
        np.array([0.0, 0.0, 1.0]),
    )
    assert 1 < slow.tau < fast.tau < 15
    assert np.linalg.norm(slow.delta) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        GyroTilt(short_s=0.0)


def test_gyro_zero_and_world_frame_do_not_matter():
    q = Rotation.from_rotvec([0.2, 0.4, -0.3])
    h = Rotation.from_rotvec([0.3, -0.4, 0.1])
    a, b = GyroTilt(), GyroTilt()
    for i in range(10):
        p = pose(0.1 * i)
        g = Rotation.from_rotvec([0.003 * i, 0.002 * i, 0])
        u = np.array([0.0, 0.0, 1.0])
        prev = a.advance(p, g.as_quat(), True, u)
        z = np.r_[p[0], q.apply(p[1:4]), q.as_quat()]
        other = b.advance(z, (h * g).as_quat(), True, q.apply(u))
        np.testing.assert_allclose(q.apply(prev[1:4]), other[1:4], atol=1.0e-10)
        np.testing.assert_allclose(
            (q * Rotation.from_quat(prev[4:])).as_matrix(),
            Rotation.from_quat(other[4:]).as_matrix(),
            atol=1.0e-10,
        )


def test_profile_is_opt_in_and_flushes():
    assert parameters("balanced-tilt", {}) == parameters("balanced-horizon", {})
    with pytest.raises(ValueError):
        parameters("balanced-tilt", dict(first_estimate=True))
    for label in ("balanced-horizon", "balanced-tilt"):
        tuning = StreamTuning(**stream_tuning(label))
        assert tuning.propagate_scale
        t = np.arange(100) * 0.01
        acc = np.tile([0.0, 0.0, 9.81], (len(t), 1))
        stream = PoseStream(np.eye(4), np.eye(3), t, acc * 0.0, acc, tuning=tuning)
        assert (stream.gyro_tilt is not None) == (label == "balanced-tilt")
        rows = []
        for i in range(4):
            p = pose(i * 0.1)
            rows.extend(stream.push(p, p, None, lambda: None))
        rows.extend(stream.flush())
        np.testing.assert_allclose(rows, [pose(0.1 * i) for i in range(4)])
