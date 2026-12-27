"""Profile isolation, packet conventions and conservative fallback."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from .turn_check import CheckedTurn, confirmed_gain
from .run_online import parameters, stream_tuning
from .streaming import PoseStream, StreamTuning


def test_agreement_and_fallback():
    for sign in (-1, 1):
        k = 0.05 * sign
        assert confirmed_gain(k, 0.06 * sign, 0.002) == pytest.approx(0.055 * sign)
        for m, s in [(-k, 0.001), (k, 0.02), (k / 3, 0.001), (0.12, 0.001),
                     (np.nan, 0.001), (0, 0)]:
            assert confirmed_gain(k, m, s) == 0.0
        assert confirmed_gain(0, k, 0.001) == 0.0


def test_camera_axes_composition_and_gap():
    K = np.array([[300., 0., 320.], [0., 290., 240.], [0., 0., 1.]])
    extrinsic = Rotation.from_rotvec([0.6, -0.5, 0.4])
    state = CheckedTurn(extrinsic.as_matrix(), K)
    steps = Rotation.from_rotvec([[0.08, -0.05, 0.01], [0.02, 0.03, -0.07]])
    rng = np.random.default_rng(42)
    xyz = rng.uniform([-1., -1., 3.], [1., 1., 8.], size=(100, 3))
    def uv(z):
        return (z @ K.T)[:, :2] / z[:, 2:]
    rows = []
    for i, rot in enumerate(steps):
        nxt = rot.apply(xyz) + [0.12, 0.04, -0.03]
        rows.append(np.column_stack([np.full(len(xyz), i), np.full(len(xyz), i+1),
                                     uv(xyz), uv(nxt), 1.0 / xyz[:, 2]]))
        xyz = nxt
    start = np.r_[0., 0., 0., 0., 0., 0., 0., 1.]
    end = np.r_[0.4, 0.3, 0., 0., 0., 0., 0., 1.]
    motion = (steps[1] * steps[0]).inv()
    imu = extrinsic * motion * extrinsic.inv()
    state.observe(start, Rotation.identity())
    state.packet(start, Rotation.identity(), None)
    state.observe(end, imu)
    state.packet(end, imu, np.vstack(rows))
    assert len(state.samples) == 1
    assert state.samples[0][0] == pytest.approx(motion.as_rotvec()[1] / .4)
    assert abs(state.samples[0][1]) < 1.e-6
    end[0] += 2.
    state.observe(end, imu)
    assert not state.samples and state.start is None


def test_empty_packets_are_not_evidence():
    state = CheckedTurn(np.eye(3), np.eye(3))
    for j in range(101):
        rate = 0.2 * np.sin(j)
        r = Rotation.from_rotvec([0.05 * np.cos(j), rate, 0.])
        row = np.r_[0.5*j, 0.2*j, 0., 0., Rotation.from_rotvec([1., 1.05, 1.] * r.as_rotvec()).as_quat()]
        state.observe(row, r)
        state.packet(row, r, np.zeros((30, 7)))
        if j in (50, 100):
            state.update()
    assert state.candidate > 0 and state.gain == 0 and not state.samples


def test_opt_in_and_lag():
    label = "balanced-turn-check"
    assert parameters(label, {}) == parameters("balanced-turn", {})
    assert "confirm_turn" not in stream_tuning("balanced-turn")
    with pytest.raises(ValueError):
        parameters(label, {"first_estimate": True})
    time = np.arange(100) * .01
    gyro = np.zeros((100, 3))
    stream = PoseStream(np.eye(4), np.eye(3), time, gyro, gyro,
                        tuning=StreamTuning(**stream_tuning(label)))
    assert isinstance(stream.course.turn, CheckedTurn)
