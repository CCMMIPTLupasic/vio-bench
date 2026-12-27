import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from .tilt_reference import correct_tilt


def fixture(speed=1.):
    t = np.arange(301)*.1
    imu = np.arange(3001)*.01
    p = np.zeros((len(t), 8))
    p[:, 0] = t
    p[:, 1] = speed*t
    p[:, 7] = 1.
    force = np.tile([0., 0., 9.81], (len(imu), 1))
    return p, imu, force


def test_constant_motion_speed_response_and_invalid_gravity():
    p, t, a = fixture(2.)
    y, diag = correct_tilt(p, t, a, speed_mps=2.)
    np.testing.assert_array_equal(y, p)
    np.testing.assert_allclose(diag[-30:, 2], .5, atol=1e-10)
    assert np.all(diag[:50, 2:] == 0)
    y, diag = correct_tilt(p, t, 0*a, speed_mps=2.)
    np.testing.assert_array_equal(y, p)
    assert not np.any(diag[:, 2:])


def test_tilt_reduces_drift_and_preserves_every_step_length():
    p, t, a = fixture()
    r = Rotation.from_euler('y', np.maximum(0., p[:, 0]-10)*.004)
    p[:, 4:] = r.as_quat()
    p[1:, 1:4] = np.cumsum(r[1:].apply([.1, 0., 0.]), axis=0)
    y, diag = correct_tilt(p, t, a, speed_mps=2.)
    assert abs(y[-1, 3]) < .8*abs(p[-1, 3])
    assert Rotation.from_quat(y[-1, 4:]).magnitude() < .08
    assert 0 < diag[:, 3].max() <= .05
    np.testing.assert_allclose(np.linalg.norm(np.diff(y[:, 1:4], axis=0), axis=1), .1)
    short, early = correct_tilt(p[:217], t[:2161], a[:2161], speed_mps=2.)
    np.testing.assert_allclose(y[:217], short, atol=1.e-12)
    np.testing.assert_allclose(diag[:217], early, atol=1.e-12)


def test_constant_acceleration_is_cancelled_by_the_velocity_difference():
    p, t, a = fixture()
    p[:, 1] += .5*.15*p[:, 0]**2
    a[:, 0] = .15
    y, diag = correct_tilt(p, t, a, speed_mps=2.)
    np.testing.assert_allclose(y, p, atol=1.e-11)
    assert diag[:, 3].max() < 1.e-10


def test_incomplete_stream_and_bad_settings():
    p, t, a = fixture()
    for opts in [dict(speed_mps=0.), dict(speed_mps=2., span_s=.5), dict(speed_mps=np.nan)]:
        with pytest.raises(ValueError):
            correct_tilt(p, t, a, **opts)
    with pytest.raises(ValueError):
        correct_tilt(p, t[:-10], a[:-10], speed_mps=2.)
    with pytest.raises(ValueError):
        correct_tilt(p, t, a[:, :2], speed_mps=2.)
    with pytest.raises(ValueError):
        correct_tilt(p, t[::-1], a, speed_mps=2.)
