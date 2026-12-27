"""Low-latency, provisional IMU poses between confirmed visual updates.

The predictor never enters the state estimator. The velocity observation is
the last complete two-step chord expressed in the IMU frame at its midpoint.
"""
from collections import deque
from queue import Queue, Empty, Full
from threading import Event, Thread
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .motion_bias import integrate


class Preview:
    """One writer publishes immutable snapshots, one reader consumes them."""

    def __init__(self, stamps, rates, max_horizon=.8):
        if not np.isfinite(max_horizon) or max_horizon <= 0:
            raise ValueError("Positive prediction horizon required")
        self.stamps, self.rates = stamps, rates
        self.max_horizon = max_horizon
        self.history = deque(maxlen=3)
        self.snapshot = None

    def publish(self, row, bias):
        if self.history and row[0] <= self.history[-1][0]:
            raise ValueError("Non-increasing publication clock")
        self.history.append(row.copy())
        if len(self.history) == 3:
            self.snapshot = self.history[0], self.history[1], self.history[2], bias.copy()

    def estimate(self, t):
        snapshot = self.snapshot
        if snapshot is None:
            return None
        a, b, c, bias = snapshot
        dt = t-c[0]
        if dt <= 0 or dt > self.max_horizon or c[0]-a[0] > self.max_horizon:
            return None
        s = self.stamps
        l, r = s.searchsorted([c[0], t], side="right")
        if not l or t-s[r-1] > .05:
            return None
        times = s[l-1:r]
        if np.any(np.diff(times) > .05):
            return None
        mid = c[0]+dt*.5
        gyro = integrate(np.array([c[0], mid, t]), times, self.rates[l-1:r]-bias)
        rb, rc = Rotation.from_quat([b[4:], c[4:]])
        velocity = rb.inv().apply(c[1:4]-a[1:4])/(c[0]-a[0])
        position = c[1:4]+(rc*gyro[1]).apply(velocity)*dt
        return np.r_[t, position, (rc*gyro[2]).as_quat()], c[0]


class ReplayClock:
    """Emit timestamps in real time independently of GPU/CPU completion.

    The consumer reads images only after arrival. A full input FIFO is an
    explicit failure, never a request to drop frames or slow the producer.
    """
    def __init__(self, stamps, directory, preview, capacity=32):
        self.stamps = np.asarray(stamps)
        if not len(self.stamps) or not np.all(np.diff(self.stamps) > 0):
            raise ValueError("Expected strictly ordered camera timestamps")
        self.preview = preview
        self.path = directory/"preview.txt"
        self.queue = Queue(maxsize=capacity)
        self.cancel = Event()
        self.thread = Thread(target=self._run, daemon=True)
        self.error = None
        self.max_queue = 0

    def _run(self):
        try:
            with self.path.open("x", buffering=1) as f:
                start = time.perf_counter()
                for k, t in enumerate(self.stamps):
                    deadline = start+(t-self.stamps[0])
                    if self.cancel.wait(max(0., deadline-time.perf_counter())):
                        return
                    arrival = time.perf_counter()
                    candidate = self.preview.estimate(t)
                    if candidate is not None:
                        pose, anchor = candidate
                        message = " ".join(f"{z:.17g}" for z in pose)
                        f.write(f"{message} {k} {anchor:.17g} {arrival:.9f} "
                                f"{time.perf_counter():.9f}\n")
                    try:
                        self.queue.put_nowait((t, deadline))
                    except Full as e:
                        raise RuntimeError("Input FIFO exceeded its capacity") from e
                    self.max_queue = max(self.max_queue, self.queue.qsize())
        except Exception as e:
            self.error = e

    def receive(self, stamp):
        if self.thread.ident is None:
            self.thread.start()
        while True:
            if self.error is not None:
                raise self.error
            try:
                t, deadline = self.queue.get(timeout=.25)
            except Empty:
                if not self.thread.is_alive():
                    raise RuntimeError("Replay clock ended unexpectedly") from self.error
                continue
            if stamp != t:
                raise ValueError("Replay clock desynchronized")
            return deadline

    def close(self):
        self.cancel.set()
        if self.thread.ident is not None:
            self.thread.join()
        if self.error is not None:
            raise self.error
