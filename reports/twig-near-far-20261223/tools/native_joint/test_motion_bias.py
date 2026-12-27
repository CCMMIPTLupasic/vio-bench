import numpy as np
from scipy.spatial.transform import Rotation

from tools.native_joint import motion_bias as mb


def test_linear_matches_ramp_on_irregular_samples_and_pose_cuts():
    stamps = np.array([0., .013, .021, .049, .06])
    t = np.array([.005, .020, .025, .06])
    rates = np.zeros((len(stamps), 3))
    rates[:, 2] = .5 + 2*stamps
    expected = .5*(t-t[0]) + t**2-t[0]**2
    rot = mb.integrate(t, stamps, rates, interpolation="linear")
    np.testing.assert_allclose(rot.as_rotvec()[:, 2], expected, atol=1e-14)


def test_linear_does_not_interpolate_a_future_bias_into_an_earlier_interval():
    stamps = np.arange(6)*.01
    rates = np.zeros((len(stamps), 3))
    t = np.array([0., .013, .027, .05])
    rot = mb.integrate(t, stamps, rates, interpolation="linear",
                       bias_times=t[1:3], biases=[[0., 1., 0.], [0., -1., 0.]])
    np.testing.assert_allclose(rot.as_rotvec()[:, 1], [0., 0., -.014, .009], atol=1e-14)
    with np.testing.assert_raises(ValueError):
        mb.integrate(t, stamps[:-1], rates[:-1], interpolation="linear")


def test_free_direction_recovers_rotation_with_wrong_translation_seed():
    rng = np.random.default_rng(42)
    points = rng.uniform([-.6, -.35, 1], [.6, .35, 1], (300, 3))
    moved = points*rng.uniform(2, 15, (len(points), 1)) - [.02, .01, .2]
    true = Rotation.from_rotvec([.002, -.003, .001])
    predicted = true.inv().apply(points)
    result = mb.rotation_correction(predicted, moved/moved[:, 2:], np.array([.04, 0., .2]), 500)
    np.testing.assert_allclose(result, true.as_rotvec(), atol=1e-6)
    assert mb.rotation_correction(predicted, moved, np.zeros(3), 500) is None


def test_bias_with_turns_and_outlier():
    rates = np.tile([-.3, .3], 100)
    bias = np.array([.001, -.005, .006])
    obs = bias + np.outer(rates, [.01, -.01, .02])
    obs[1] += .2
    np.testing.assert_allclose(mb.fit_bias(rates, obs), bias, atol=1e-4)
    one_side = np.tile(bias, (100, 1))
    np.testing.assert_allclose(mb.fit_bias(np.ones(100), one_side), bias, atol=1e-9)


def trajectory():
    t = np.arange(61)*.1
    poses = np.zeros((len(t), 8))
    poses[:, 0] = t
    poses[:, 3] = np.maximum(0, t-2)
    poses[:, 7] = 1
    return poses


def test_calibration_skips_stationary_blocks_and_uses_completed_pairs(monkeypatch):
    poses = trajectory()
    bias = np.array([.001, -.005, .006])
    seen = []
    def measure(a, b, *args):
        seen.extend([a, b])
        return bias*.2
    monkeypatch.setattr(mb, "image_correction", measure)
    stream = mb.calibrate(poses, Rotation.identity(len(poses)), np.eye(4),
                          np.eye(3), int, warmup=2, update=1)
    index, result = next(stream)
    assert (min(seen), max(seen), index) == (20, 40, 40)
    np.testing.assert_allclose(result, bias, atol=1e-9)


def test_later_bias_never_rewrites_the_prefix():
    poses = trajectory()
    stamps = np.arange(601)*.01
    bias = np.array([0., .005, 0.])
    omega = np.tile(bias, (len(stamps), 1))
    first = [(30, bias)]
    second = first + [(45, -bias)]
    a = mb.apply_heading(poses, stamps, omega, np.eye(4), first)
    b = mb.apply_heading(poses, stamps, omega, np.eye(4), second)
    np.testing.assert_allclose(a, poses, atol=1e-10)
    np.testing.assert_array_equal(a[:46], b[:46])
    assert abs(b[-1, 1]) > .001


def test_slow_camera_still_collects_motion_only_bias(monkeypatch):
    poses = trajectory()
    poses[:, 0] *= 1.95
    monkeypatch.setattr(mb, "image_correction", lambda *args: np.zeros(3))
    updates = list(mb.calibrate(poses, Rotation.identity(len(poses)), np.eye(4),
                                np.eye(3), int, warmup=2, update=1))
    assert updates and updates[0][0] == 40  # ten eligible pairs after motion begins at pose 20
