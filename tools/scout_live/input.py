"""Bounded, transport-independent, single-consumer RGB-D/IMU ingress.

Source timestamps are integer nanoseconds on one calibrated sensor clock.
Receipt timestamps are monotonic nanoseconds and never replace source time.
Depth is registered optical Z in metres, not range or inverse depth. Drivers
must rectify/register images and correct clock offsets before this boundary.
"""

from collections import deque
from dataclasses import dataclass
from numbers import Integral
from threading import Lock
import time

import numpy as np


class StreamFault(RuntimeError):
    """The session requires an explicit restart after an input discontinuity."""


def _ns(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("Expected nonnegative integer nanoseconds")
    return int(value)


def _copy(value, shape=None, dtype=None):
    result = np.array(value, dtype=dtype, copy=True)
    if shape is not None and result.shape != shape:
        raise ValueError("Unexpected measurement shape")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class ImuSample:
    stamp_ns: int
    omega_rad_s: np.ndarray
    specific_force_m_s2: np.ndarray


@dataclass(frozen=True)
class MetricFrame:
    stamp_ns: int
    received_monotonic_ns: int
    gray: np.ndarray
    depth_m: np.ndarray


@dataclass(frozen=True)
class Packet:
    frame: MetricFrame
    imu: tuple
    previous_frame_ns: object

    def relative_imu(self):
        """Return seconds relative to the frame, avoiding float epoch rounding."""
        t = np.array([(row.stamp_ns-self.frame.stamp_ns)*1.e-9 for row in self.imu])
        return (t, np.stack([r.omega_rad_s for r in self.imu]),
                np.stack([r.specific_force_m_s2 for r in self.imu]))


class LiveInput:
    """Thread-safe producers, one consumer. No drops, blocking waits or files.

    Overflow, missing IMU support and broken timestamp ordering latch a fault.
    Recovery creates a new session and odometry epoch. No synthetic measurements
    or zero gyro samples are inserted. Queue capacities and tolerances must be
    chosen for the actual sensors; they are not fitted robot calibration.
    """

    def __init__(self, *, image_shape, frame_capacity, imu_capacity,
                 max_imu_gap_ns, max_depth_skew_ns):
        if (len(image_shape) != 2 or any(isinstance(v, bool) or
                not isinstance(v, Integral) or v <= 0 for v in image_shape)):
            raise ValueError("Expected grayscale image height and width")
        for value in (frame_capacity, imu_capacity, max_imu_gap_ns):
            if _ns(value) < 1:
                raise ValueError("Positive capacities and IMU gap required")
        self.shape = tuple(image_shape)
        self.frame_capacity, self.imu_capacity = frame_capacity, imu_capacity
        self.max_gap, self.max_skew = max_imu_gap_ns, _ns(max_depth_skew_ns)
        self._frames, self._imu = deque(), deque()
        self._lock = Lock()
        self._last_frame = self._last_imu = self._previous = None
        self._fault = None
        self._frames_seen = self._imu_seen = self._emitted = 0
        self._peak_frames = self._peak_imu = 0

    def _healthy(self):
        if self._fault is not None:
            raise StreamFault(self._fault)

    def _fail(self, reason):
        self._fault = reason
        raise StreamFault(reason)

    def push_imu(self, stamp_ns, omega_rad_s, specific_force_m_s2):
        stamp = _ns(stamp_ns)
        rate = _copy(omega_rad_s, (3,), np.float64)
        force = _copy(specific_force_m_s2, (3,), np.float64)
        if not np.isfinite(rate).all() or not np.isfinite(force).all():
            raise ValueError("Finite SI IMU measurements required")
        with self._lock:
            self._healthy()
            if self._last_imu is not None and stamp <= self._last_imu:
                self._fail("IMU clock repeated or moved backwards")
            if len(self._imu) == self.imu_capacity:
                self._fail("IMU queue overflow; restart rather than drop samples")
            self._imu.append(ImuSample(stamp, rate, force))
            self._last_imu = stamp
            self._imu_seen += 1
            self._peak_imu = max(self._peak_imu, len(self._imu))

    def push_frame(self, stamp_ns, gray, depth_m, *, depth_stamp_ns,
                   received_monotonic_ns=None):
        stamp, depth_stamp = _ns(stamp_ns), _ns(depth_stamp_ns)
        receipt = _ns(time.monotonic_ns() if received_monotonic_ns is None
                      else received_monotonic_ns)
        gray = np.asarray(gray)
        depth = np.asarray(depth_m)
        if gray.dtype != np.uint8 or gray.shape != self.shape or depth.shape != self.shape:
            raise ValueError("Registered grayscale uint8 and optical-Z images required")
        if not np.issubdtype(depth.dtype, np.floating):
            raise ValueError("Depth must use floating point metres, with NaN for missing pixels")
        if np.isinf(depth).any() or np.any(np.isfinite(depth) & (depth <= 0)):
            raise ValueError("Depth must be positive metres or NaN")
        if abs(depth_stamp-stamp) > self.max_skew:
            raise ValueError("Unsynchronized depth/image exposure")
        frame = MetricFrame(stamp, receipt, _copy(gray), _copy(depth))
        with self._lock:
            self._healthy()
            if self._last_frame is not None and stamp <= self._last_frame:
                self._fail("Camera clock repeated or moved backwards")
            if len(self._frames) == self.frame_capacity:
                self._fail("Camera queue overflow; restart rather than drop frames")
            self._frames.append(frame)
            self._last_frame = stamp
            self._frames_seen += 1
            self._peak_frames = max(self._peak_frames, len(self._frames))

    def pop_ready(self):
        """Return the oldest frame and its causal IMU interval, or None.

        Wait for the IMU timestamp watermark to reach the camera exposure.
        A later sample may prove arrival readiness, but its measured values
        never enter the packet. Between samples the backend can hold the last
        value. Keep that left endpoint for the next interval.
        """
        with self._lock:
            self._healthy()
            if (not self._frames or not self._imu or
                    self._imu[-1].stamp_ns < self._frames[0].stamp_ns):
                return None
            frame = self._frames[0]
            rows = []
            for sample in self._imu:
                if sample.stamp_ns > frame.stamp_ns:
                    break
                rows.append(sample)
            if not rows or (self._previous is not None and rows[0].stamp_ns > self._previous):
                self._fail("Missing IMU left endpoint")
            times = [r.stamp_ns for r in rows] + [frame.stamp_ns]
            if any(b-a > self.max_gap for a, b in zip(times, times[1:])):
                self._fail("Gap in IMU support at the camera exposure")
            packet = Packet(frame, tuple(rows), self._previous)
            self._frames.popleft()
            for _ in range(len(rows)-1):
                self._imu.popleft()
            self._previous = frame.stamp_ns
            self._emitted += 1
            return packet

    def snapshot(self):
        with self._lock:
            return dict(frames_seen=self._frames_seen, imu_seen=self._imu_seen,
                        packets_emitted=self._emitted, queued_frames=len(self._frames),
                        queued_imu=len(self._imu), peak_frames=self._peak_frames,
                        peak_imu=self._peak_imu, fault=self._fault)
