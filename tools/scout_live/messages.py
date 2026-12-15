"""Decode ROS 1/2-shaped messages without importing either ROS distribution.

Raw Image and supported CompressedImage messages share the same timestamp checks. Camera registration/rectification and
clock-offset calibration belong to the sensor driver, not to this decoder.
"""

import time
from numbers import Integral

import numpy as np

from .input import _ns


def stamp_ns(header):
    stamp = header.stamp
    if hasattr(stamp, "sec") and hasattr(stamp, "nanosec"):
        sec, ns = stamp.sec, stamp.nanosec
    elif hasattr(stamp, "secs") and hasattr(stamp, "nsecs"):
        sec, ns = stamp.secs, stamp.nsecs
    else:
        raise ValueError("Expected a ROS 1 or ROS 2 source timestamp")
    sec, ns = _ns(sec), _ns(ns)
    if ns >= 1_000_000_000:
        raise ValueError("Nanosecond field must be below one second")
    return sec*1_000_000_000 + ns


def _image(message, kind, channels=1):
    h, w, step = message.height, message.width, message.step
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v <= 0
           for v in (h, w, step)):
        raise ValueError("Positive image dimensions and byte stride required")
    if message.is_bigendian not in (0, 1):
        raise ValueError("Invalid image endianness")
    dtype = np.dtype((">" if message.is_bigendian else "<") + kind)
    pixel_bytes = dtype.itemsize*channels
    if step < w*pixel_bytes:
        raise ValueError("Image row stride is too small")
    data = memoryview(message.data)
    if not data.c_contiguous or data.nbytes != h*step:
        raise ValueError("Image payload does not match height and byte stride")
    # Row padding need not be a multiple of the pixel type width.
    shape = (h, w) if channels == 1 else (h, w, channels)
    strides = (step, pixel_bytes) if channels == 1 else (step, pixel_bytes, dtype.itemsize)
    return np.ndarray(shape, dtype=dtype, buffer=data, strides=strides)


def gray_image(message):
    if hasattr(message, "format"):
        from .compressed import compressed_gray
        return compressed_gray(message)
    if message.encoding in ("mono8", "8UC1"):
        return _image(message, "u1").copy()
    if message.encoding not in ("rgb8", "bgr8"):
        raise ValueError("Expected raw mono8, rgb8 or bgr8 image")
    import cv2
    values = _image(message, "u1", 3)
    code = cv2.COLOR_RGB2GRAY if message.encoding == "rgb8" else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(values, code)


def depth_metres(message, *, metres_per_unit):
    if (isinstance(metres_per_unit, bool) or not np.isfinite(metres_per_unit)
            or metres_per_unit <= 0):
        raise ValueError("Explicit positive depth scale in metres required")
    if hasattr(message, "format"):
        from .compressed import depth_png
        values = depth_png(message).astype(np.float64)
    else:
        encodings = {"16UC1": "u2", "32FC1": "f4"}
        if message.encoding not in encodings:
            raise ValueError("Expected raw 16UC1 or 32FC1 optical-Z depth")
        values = _image(message, encodings[message.encoding]).astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        scaled = values*metres_per_unit
    valid = (np.isfinite(scaled) & (scaled > 0) &
             (scaled <= np.finfo(np.float32).max))
    result = np.full(values.shape, np.nan, np.float32)
    result[valid] = scaled[valid]
    result[result <= 0] = np.nan
    return result


def push_rgbd_messages(stream, color, depth, *, optical_frame_id,
                       metres_per_unit, received_monotonic_ns=None):
    """Both images must already be registered in the calibrated optical frame."""
    receipt = time.monotonic_ns() if received_monotonic_ns is None else received_monotonic_ns
    if (not optical_frame_id or color.header.frame_id != optical_frame_id or
            depth.header.frame_id != optical_frame_id):
        raise ValueError("Expected images registered in the configured optical frame")
    stream.push_frame(stamp_ns(color.header), gray_image(color),
                      depth_metres(depth, metres_per_unit=metres_per_unit),
                      depth_stamp_ns=stamp_ns(depth.header),
                      received_monotonic_ns=receipt)


def push_imu_message(stream, message, *, imu_frame_id, time_offset_ns):
    """Use measured angular velocity/specific force, never IMU orientation."""
    if not imu_frame_id or message.header.frame_id != imu_frame_id:
        raise ValueError("Unexpected IMU coordinate frame")
    if isinstance(time_offset_ns, bool) or not isinstance(time_offset_ns, Integral):
        raise ValueError("Calibrated signed integer clock offset required")
    w, a = message.angular_velocity, message.linear_acceleration
    stream.push_imu(stamp_ns(message.header)+int(time_offset_ns),
                    [w.x, w.y, w.z], [a.x, a.y, a.z])
