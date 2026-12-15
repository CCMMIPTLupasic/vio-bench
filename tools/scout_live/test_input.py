import numpy as np
import pytest

from .input import LiveInput, StreamFault
from .frames import imu_pose_to_base


def source(**options):
    settings = dict(image_shape=(2, 3), frame_capacity=3, imu_capacity=16,
                    max_imu_gap_ns=10, max_depth_skew_ns=0)
    return LiveInput(**dict(settings, **options))


def image(stream, t, depth=None):
    gray = np.zeros((2, 3), np.uint8)
    depth = np.ones((2, 3), np.float32) if depth is None else depth
    stream.push_frame(t, gray, depth, depth_stamp_ns=t,
                      received_monotonic_ns=12345)
    return gray, depth


def imu(stream, *times):
    for t in times:
        stream.push_imu(t, [t, 0, 0], [0, 0, 9.81])


def test_packets_preserve_left_endpoint_exclude_future_values_and_do_not_alias():
    stream = source()
    imu(stream, 0, 5)
    gray, depth = image(stream, 7)
    assert stream.pop_ready() is None
    gray[:] = 99
    depth[:] = 42
    imu(stream, 10)
    first = stream.pop_ready()
    assert [r.stamp_ns for r in first.imu] == [0, 5]
    assert first.previous_frame_ns is None
    assert first.frame.received_monotonic_ns == 12345
    assert not first.frame.gray.any() and (first.frame.depth_m == 1).all()
    with pytest.raises(ValueError):
        first.frame.gray[0, 0] = 2
    image(stream, 12)
    imu(stream, 15)
    second = stream.pop_ready()
    assert second.previous_frame_ns == 7
    assert [r.stamp_ns for r in second.imu] == [5, 10]
    assert stream.pop_ready() is None
    assert stream.snapshot()["queued_imu"] == 2


def test_epoch_nanoseconds_are_subtracted_before_conversion_to_seconds():
    stream = source(max_imu_gap_ns=100)
    epoch = 1_800_000_000_000_000_000
    imu(stream, epoch, epoch+10, epoch+20)
    image(stream, epoch+15)
    times, omega, force = stream.pop_ready().relative_imu()
    np.testing.assert_allclose(times, [-15.e-9, -5.e-9], rtol=1.e-15)
    assert omega.shape == force.shape == (2, 3)


@pytest.mark.parametrize("kind", ["camera", "imu"])
def test_queue_overflow_latches_fault_without_silent_drops(kind):
    stream = source(frame_capacity=1, imu_capacity=1)
    push = (lambda t: image(stream, t)) if kind == "camera" else (lambda t: imu(stream, t))
    push(1)
    with pytest.raises(StreamFault, match="overflow"):
        push(2)
    with pytest.raises(StreamFault):
        stream.pop_ready()
    assert stream.snapshot()["fault"] is not None


@pytest.mark.parametrize("kind", ["camera", "imu"])
@pytest.mark.parametrize("second", [10, 9])
def test_clock_repeat_or_reset_requires_new_session(kind, second):
    stream = source()
    push = (lambda t: image(stream, t)) if kind == "camera" else (lambda t: imu(stream, t))
    push(10)
    with pytest.raises(StreamFault, match="clock"):
        push(second)


def test_missing_left_endpoint_and_stale_gyro_are_not_zero_filled():
    stream = source()
    image(stream, 20)
    imu(stream, 21)
    with pytest.raises(StreamFault, match="left endpoint"):
        stream.pop_ready()
    stream = source()
    imu(stream, 0, 15)
    image(stream, 12)
    with pytest.raises(StreamFault, match="Gap"):
        stream.pop_ready()


def test_gap_is_detected_before_releasing_a_later_packet():
    stream = source()
    imu(stream, 0, 5, 10)
    image(stream, 7)
    stream.pop_ready()
    image(stream, 30)
    imu(stream, 35)
    with pytest.raises(StreamFault, match="Gap"):
        stream.pop_ready()
    assert stream.snapshot()["packets_emitted"] == 1


def test_registered_depth_requires_metric_float_and_missing_pixels_remain_missing():
    stream = source()
    with pytest.raises(ValueError, match="floating"):
        image(stream, 1, np.ones((2, 3), np.uint16))
    with pytest.raises(ValueError, match="positive"):
        image(stream, 1, np.zeros((2, 3), np.float32))
    imu(stream, 0, 2)
    image(stream, 1, np.full((2, 3), np.nan, np.float32))
    assert np.isnan(stream.pop_ready().frame.depth_m).all()


def test_depth_sync_and_integer_source_clock_are_explicit():
    stream = source()
    with pytest.raises(ValueError, match="integer"):
        imu(stream, 1.5)
    with pytest.raises(ValueError, match="Unsynchronized"):
        stream.push_frame(1, np.zeros((2, 3), np.uint8), np.ones((2, 3)),
                          depth_stamp_ns=2)
    assert stream.snapshot()["frames_seen"] == 0


def test_long_session_ingress_remains_bounded_without_length_known_ahead():
    stream = source()
    imu(stream, 0)
    for k in range(1, 2001):
        imu(stream, k*5)
        image(stream, k*5)
        assert stream.pop_ready().frame.stamp_ns == k*5
    stats = stream.snapshot()
    assert stats["packets_emitted"] == 2000
    assert stats["peak_imu"] == 2 and stats["peak_frames"] == 1
    assert stats["queued_imu"] == 1


def test_base_pose_removes_rotated_lever_arm_not_just_world_translation():
    base = np.eye(4)
    base[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    base[:3, 3] = [3, 4, .2]
    mount = np.eye(4)
    mount[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    mount[:3, 3] = [.5, .2, .8]
    measured_imu_pose = base @ mount
    np.testing.assert_allclose(imu_pose_to_base(measured_imu_pose, mount), base, atol=1.e-12)
    bad = mount.copy()
    bad[0, 0] = -1
    with pytest.raises(ValueError, match="Proper rotation"):
        imu_pose_to_base(base, bad)
