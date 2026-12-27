"""Nonblocking, single-worker route feedback for an already initialized metric trajectory."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager

import numpy as np
from tools.route_map.fusion import MapOffset, rate_limit
from tools.route_map.localizer import Localizer, row


class RouteFeedback(AbstractContextManager):
    """Call update from one odometry thread. Pass gray only on selected lookup frames.

    Odometry must already be in the map frame. Keep feeding the *uncorrected*
    pose, including when a lookup is pending. At most one frame is in flight.
    """

    def __init__(self, model, max_latency=2.0):
        if not np.isfinite(max_latency) or max_latency <= 0:
            raise ValueError("Invalid maximum latency")
        self.model = model
        self.max_latency = max_latency
        self.state = MapOffset()
        self.executor = ThreadPoolExecutor(1, thread_name_prefix="route")
        self.pending = None
        self.time = None
        self.applied = np.zeros(3)
        self.submitted = self.skipped = self.updates = self.stale = 0
        self.closed = False

    @classmethod
    def load(cls, path, **kwargs):
        return cls(Localizer(path), **kwargs)

    def update(self, pose, gray=None, seed=0):
        """Return a copy in TUM order. Background failures surface on the next poll."""
        if self.closed:
            raise RuntimeError("Feedback is closed")
        out = np.array(pose, dtype=float, copy=True)
        if (
            out.shape != (8,)
            or not np.isfinite(out).all()
            or np.linalg.norm(out[4:]) < 1e-10
        ):
            raise ValueError("Expected timestamp, position and nonzero xyzw quaternion")
        if gray is not None and (
            gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size
        ):
            raise ValueError("Expected uint8 grayscale")
        t = out[0]
        if self.time is not None and t <= self.time:
            raise ValueError("Nonmonotone time")
        if self.pending is not None and self.pending.done():
            future, self.pending = self.pending, None
            candidate = future.result()
            if t - self.source[0] > self.max_latency:
                self.stale += 1
            elif self.state.push(self.source, row(0, 0, self.source[0], candidate)):
                self.updates += 1
        if gray is not None:
            if self.pending is None:
                self.source = out.copy()
                self.pending = self.executor.submit(
                    self.model.locate, gray.copy(), seed
                )
                self.submitted += 1
            else:
                self.skipped += 1
        dt = t - self.time if self.time is not None else 0.0
        self.applied = rate_limit(self.applied, self.state.offset, dt)
        self.time = t
        out[1:4] += self.applied
        return out

    def __exit__(self, *args):
        self.closed = True
        self.executor.shutdown(wait=True)
        if args[0] is None and self.pending is not None:
            self.pending.result()
