from types import SimpleNamespace as NS
import numpy as np
import pytest

from .input import LiveInput
from .messages import depth_metres, gray_image, push_imu_message, push_rgbd_messages, stamp_ns


def header(ns, frame="camera_optical", ros2=True):
    sec, sub = divmod(ns, 1_000_000_000)
    stamp = NS(sec=sec, nanosec=sub) if ros2 else NS(secs=sec, nsecs=sub)
    return NS(stamp=stamp, frame_id=frame)


def msg(values, encoding, *, padding=0, big=False):
    data = np.asarray(values)
    h, w = data.shape[:2]
    raw = data.astype(data.dtype.newbyteorder(">" if big else "<")).tobytes()
    row_bytes = len(raw)//h
    payload = b"".join(raw[k*row_bytes:(k+1)*row_bytes]+b"\xff"*padding for k in range(h))
    return NS(header=header(10), height=h, width=w, step=row_bytes+padding,
              is_bigendian=int(big), encoding=encoding, data=payload)


@pytest.mark.parametrize("ros2", [True, False])
def test_ros_timestamps_preserve_epoch_precision(ros2):
    t = 1_800_000_000_123_456_789
    assert stamp_ns(header(t, ros2=ros2)) == t


@pytest.mark.parametrize("big", [True, False])
def test_mm_depth_respects_endianness_and_odd_byte_padding(big):
    message = msg(np.array([[1000, 0], [2000, 3500]], np.uint16),
                  "16UC1", padding=1, big=big)
    depth = depth_metres(message, metres_per_unit=.001)
    np.testing.assert_allclose(depth, [[1, np.nan], [2, 3.5]])
    assert depth.dtype == np.float32


def test_float_depth_and_explicit_units_keep_unknown_pixels_unknown():
    message = msg(np.array([[1.25, np.nan], [np.inf, -1]], np.float32), "32FC1")
    np.testing.assert_allclose(depth_metres(message, metres_per_unit=1.),
                               [[1.25, np.nan], [np.nan, np.nan]])
    with pytest.raises(ValueError, match="positive depth scale"):
        depth_metres(message, metres_per_unit=0)
    message.data = message.data[:-1]
    with pytest.raises(ValueError, match="payload"):
        depth_metres(message, metres_per_unit=1.)


def test_rgb_and_bgr_decode_the_same_physical_colors_with_padding():
    colors = np.array([[[255, 0, 0], [0, 255, 0]]], np.uint8)
    np.testing.assert_array_equal(gray_image(msg(colors, "rgb8", padding=2)),
                                  gray_image(msg(colors[..., ::-1], "bgr8", padding=2)))


def test_message_adapter_to_causal_packet_with_calibrated_time_offset():
    stream = LiveInput(image_shape=(1, 2), frame_capacity=2, imu_capacity=4,
                       max_imu_gap_ns=10, max_depth_skew_ns=0)
    for t in (0, 10):
        sample = NS(header=header(t, "imu"), angular_velocity=NS(x=0, y=0, z=1),
                    linear_acceleration=NS(x=0, y=0, z=9.81))
        push_imu_message(stream, sample, imu_frame_id="imu", time_offset_ns=2)
    color = msg(np.array([[1, 2]], np.uint8), "mono8")
    depth = msg(np.array([[1000, 2000]], np.uint16), "16UC1")
    push_rgbd_messages(stream, color, depth, optical_frame_id="camera_optical",
                       metres_per_unit=.001, received_monotonic_ns=99)
    packet = stream.pop_ready()
    assert packet.frame.stamp_ns == 10
    assert [r.stamp_ns for r in packet.imu] == [2]
    np.testing.assert_allclose(packet.frame.depth_m, [[1, 2]])
    depth.header.frame_id = "raw_depth_optical"
    with pytest.raises(ValueError, match="registered"):
        push_rgbd_messages(stream, color, depth, optical_frame_id="camera_optical",
                           metres_per_unit=.001)
