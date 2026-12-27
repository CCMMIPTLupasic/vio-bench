"""Tests for independent yaw gain and symmetric ray weighting."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from .turn_gain import TurnGain
from .joint_packet import _weighted_median, _ray_weights, PacketNoise
from .run_online import parameters, stream_tuning
from .streaming import StreamTuning, PoseStream


def synthetic(kx, ky, move=True):
    model = TurnGain(np.eye(3))
    raw = vision = Rotation.identity()
    for i in range(61):
        if i:
            rate = np.array([0.15 * np.sin(i), 0.3 * np.cos(0.5 * i), 0.0])
            raw = raw * Rotation.from_rotvec(0.5 * rate)
            corrected = rate * [1.0 + kx, 1.0 + ky, 1.0] + np.array(
                [0.001, -0.002, 0.0]
            )
            vision = vision * Rotation.from_rotvec(0.5 * corrected)
        model.observe(np.r_[0.5 * i, 0.2 * i * move, 0.0, 0.0, vision.as_quat()], raw)
        if i == 30:
            model.update()
            assert model.gain == 0.0
    model.update()
    return model


@pytest.mark.parametrize("ky", [0.05, -0.05])
def test_two_consistent_turn_estimates(ky):
    model = synthetic(0.0, ky)
    assert model.gain == pytest.approx(ky, abs=0.0002)
    start = Rotation.from_rotvec([0.0, 0.4, 0.0])
    step = Rotation.from_rotvec([0.0, 0.2, 0.0])
    adjusted = model.correct(
        start, step, np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    )
    assert adjusted.as_rotvec()[1] == pytest.approx(0.2 * (1.0 + ky), abs=0.0001)
    assert step.as_rotvec()[1] == pytest.approx(0.2)
    model.observe(np.r_[40.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], Rotation.identity())
    assert model.gain == 0.0 and not model.history


def test_reject_common_gain_and_missing_motion():
    assert synthetic(0.05, 0.05).gain == 0.0
    assert synthetic(0.04, 0.0).gain == 0.0
    assert synthetic(0.0, 0.05, False).gain == 0.0
    assert synthetic(0.0, 0.3).gain == 0.0
    with pytest.raises(ValueError):
        TurnGain(np.eye(3), span=0.0)


def test_ray_weight_symmetry_and_scale():
    K = np.array([[200.0, 0.0, 320.0], [0.0, 250.0, 200.0], [0.0, 0.0, 1.0]])
    points = np.array(
        [
            [0, 1, 320, 200, 320, 200, 1],
            [0, 1, 520, 200, 520, 200, 1],
            [0, 1, 320, 450, 320, 200, 1],
        ],
        float,
    )
    w = _ray_weights(points, K, 1.0)
    assert w.mean() == pytest.approx(1.0)
    assert w[0] == pytest.approx(2 * w[1])
    assert w[0] == pytest.approx(1.5 * w[2])
    np.testing.assert_array_equal(
        w, _ray_weights(points[:, [1, 0, 4, 5, 2, 3, 6]], K, 1.0)
    )
    assert _weighted_median(np.array([2.0, 1.0, 4.0, 3.0]), np.ones(4)) == 2.5
    with pytest.raises(ValueError):
        PacketNoise(ray_power=-1.0)


def test_preset_keeps_baseline_available():
    assert parameters("balanced-turn", {}) == parameters("balanced-tilt", {})
    with pytest.raises(ValueError):
        parameters("balanced-turn", dict(first_estimate=True))
    for label in ("balanced-turn", "balanced-tilt", "balanced"):
        clock = np.arange(100) * 0.01
        imu = np.zeros((100, 3))
        opts = StreamTuning(**stream_tuning(label))
        stream = PoseStream(np.eye(4), np.eye(3), clock, imu, imu, tuning=opts)
        assert (stream.course.turn is not None) == (label == "balanced-turn")
        assert stream.noise.ray_power == float(label == "balanced-turn")
