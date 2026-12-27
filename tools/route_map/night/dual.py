"""One causal CPU interface for stripe observations and prebuilt landmark maps.

The first source to deliver an actionable correction locks the frame for the
session. Never add two offsets derived in different frames. Restart for a new
route. Raw odometry must be in the frame used to build the map.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager

import numpy as np
from tools.route_map.localizer import row
from tools.route_map.night.heading import Config, PoseFeedback
from tools.route_map.night.lowcrop import estimate, sample
from tools.route_map.night.steer import Policy, RowDirection
from tools.route_map.night.transfer import body, cam


class Navigation(AbstractContextManager):
    def __init__(
        self, K, T, model=None, max_age=2.0, policy=Policy(support=2, gain=0.7)
    ):
        self.K = np.array(K, float)
        self.T = np.array(T, float)
        if (
            self.K.shape != (3, 3)
            or self.T.shape != (4, 4)
            or not np.isfinite(self.K).all()
            or not np.isfinite(self.T).all()
            or min(self.K[0, 0], self.K[1, 1]) <= 0
        ):
            raise ValueError("Invalid calibration")
        if not np.isfinite(max_age) or max_age <= 0:
            raise ValueError("Expected positive max age")
        self.rows = RowDirection(policy)
        self.route = PoseFeedback(Config(gain=0.2))
        self.model = model
        self.max_age = max_age
        self.mode = None
        self.executor = ThreadPoolExecutor(1, thread_name_prefix="place")
        self.future = None
        self.last = None
        self.submitted = self.stale = self.skipped = self.row_count = self.polls = 0
        self.closed = False

    def update(
        self, pose, gray=None, inv_depth=None, lookup=False, seed=0, travel=None
    ):
        """One body pose in TUM order. Optional rectified uint8 left image, and
        uint16 inverse depth (4000/z in metres) sampled at [::3,::3].
        Set lookup only after passing the last keyframe and the buffer interval.
        """
        if self.closed:
            raise RuntimeError("Closed")
        x = np.array(pose, float, copy=True)
        if (
            x.shape != (8,)
            or not np.isfinite(x).all()
            or np.linalg.norm(x[4:]) < 1e-10
            or self.last is not None
            and x[0] <= self.last
        ):
            raise ValueError("Invalid pose or timestamp")
        if gray is not None and (
            gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size
        ):
            raise ValueError("Expected grayscale image")
        if inv_depth is not None and (
            gray is None
            or inv_depth.shape != gray[::3, ::3].shape
            or inv_depth.dtype != np.uint16
        ):
            raise ValueError("Expected uint16 depth on three-pixel grid")
        if lookup and (self.model is None or gray is None):
            raise ValueError("Missing map or image")
        if travel is not None and (
            not np.isfinite(travel) or travel < 0 or inv_depth is None or not lookup
        ):
            raise ValueError(
                "Incremental mapping requires depth and travelled distance"
            )
        self.last = x[0]
        if self.future is not None and self.future.done():
            value = self.future.result()
            self.future = None
            self.polls += 1
            if x[0] - self.source[0] > self.max_age:
                self.stale += 1
            elif self.mode != "rows":
                self.route.push(self.source, row(0, 0, self.source[0], value), x[0])
                if self.route.n:
                    self.mode = "map"
        if self.mode != "map":
            f = None
            if inv_depth is not None:
                p, r = sample(gray, inv_depth, self.K)
                f = estimate(p, r, np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]))
                self.row_count += 1
            adjusted = self.rows.step(cam(x[None], self.T)[0], f)
            if self.rows.updates:
                self.mode = "rows"
                return body(adjusted[None], self.T)[0]
        if lookup:
            if self.future is None:
                self.source = x.copy()
                args = () if travel is None else (x.copy(), inv_depth.copy(), travel)
                self.future = self.executor.submit(
                    self.model.locate, gray.copy(), seed, *args
                )
                self.submitted += 1
            else:
                self.skipped += 1
        return self.route.advance(x)

    def __exit__(self, *args):
        self.closed = True
        self.executor.shutdown(wait=True)
        if args[0] is None and self.future is not None:
            self.future.result()
