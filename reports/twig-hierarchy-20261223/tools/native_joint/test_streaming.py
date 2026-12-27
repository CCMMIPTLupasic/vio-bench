import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from . import motion_bias as mb
from .joint_packet import PacketNoise, refine_joint
from .packet_scale import integrated_rotation
from .streaming import CourseStream, PoseStream, TiltStream
from .tilt_reference import correct_tilt


def replay(n=180, period=.1):
    t = np.arange(n) * period
    r = Rotation.from_euler("zyx", np.c_[t*.03, .04*np.sin(t), np.zeros(n)])
    p = np.c_[.5*t, .1*np.sin(t*.8), .02*t]
    poses = np.column_stack((t, p, r.as_quat()))
    s = np.arange(-.03, t[-1]+.01, .0065)
    rates = np.column_stack((.003*np.cos(s), .04*np.cos(s), .03+s*.001))
    force = np.column_stack((.1*np.sin(s), -.12*np.sin(s), 9.81+.1*np.cos(s)))
    return poses, s, rates, force


@pytest.mark.parametrize("delay", [False, True])
def test_tilt_matches_batch(delay):
    p, s, rates, force = replay()
    if delay:
        s = s+.2
    expected, hist = correct_tilt(p, s, force, speed_mps=2.)
    assert np.max(hist[:, -1]) > 1.e-4
    tilt = TiltStream(s, force)
    actual = np.array([tilt.advance(row) for row in p])
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    assert len(tilt.history) <= 51


@pytest.mark.parametrize("period", [.1, .2])
def test_streaming_heading_with_bias_changes_matches_batch(monkeypatch, period):
    p, s, rates, force = replay(period=period)
    monkeypatch.setattr(mb, "image_correction", lambda a, b, *args: np.array([0, .0001*a, 0]))
    K, T = np.eye(3), np.eye(4)
    raw = mb.integrate(p[:, 0], s, rates)
    updates = list(mb.calibrate(p, raw, T, K, lambda i: i, warmup=4, update=2))
    assert len(updates) > 2
    expected = mb.apply_heading(p, s, rates, T, updates)
    gyro, _ = integrated_rotation(p[:, 0], s, rates, updates)
    course = CourseStream(T, K, s, rates, warmup=4, update=2)
    result = [course.advance(x, x, i) for i, x in enumerate(p)]
    np.testing.assert_allclose([r[0] for r in result], expected, atol=1e-9)
    np.testing.assert_allclose([r[1].as_matrix() for r in result], gyro.as_matrix(), atol=1e-9)
    assert course.count == len(updates)


@pytest.mark.parametrize("n", [179, 180])
def test_publication_is_immutable_and_final_frame_is_flushed_once(n):
    p, s, rates, force = replay(n)
    gyro, covered = integrated_rotation(p[:, 0], s, rates, [])
    K, T = np.eye(3), np.eye(4)
    noise = PacketNoise(anchor_distance=5., cross_track_px=1.2)
    observe = lambda: np.empty((0, 7))
    q, _ = refine_joint(p, np.arange(n), gyro, covered, lambda k: observe(), K, T, noise)
    expected, _ = correct_tilt(q, s, force, speed_mps=2.)
    live = PoseStream(T, K, s, rates, force)
    live.course._observe = lambda p, im: None
    emitted = []
    for i, row in enumerate(p):
        new = live.push(row, row, None, observe)
        assert len(new) == (1 if i == 0 else 0 if i % 2 else 2)
        emitted += new
        np.testing.assert_allclose(emitted, expected[:len(emitted)], atol=1e-9)
    emitted += live.flush()
    np.testing.assert_allclose(emitted, expected, atol=1e-9)
    assert not live.flush()
    with pytest.raises(ValueError):
        live.push(p[-1], p[-1], None, observe)
