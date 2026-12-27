"""Experimental calibrated yaw prior with a bounded visual residual.

The input rotation is the current pose after tilt correction. This module
does not edit raw gyro samples. Supply the rig-specific scale correction
as a dimensionless fraction. No training data or ground truth is read.
"""

from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation


class RobustTurn:
    """Track increments in two world frames, before velocity-window optimization.

    Native poses enter on each push. The two corrected poses are consumed
    together when the triplet is complete. Keeping a copy prevents aliasing
    a still mutable graph buffer. No estimate earlier than t is revised.
    """

    def __init__(self, *, rate_correction, mode):
        self.mode = mode
        self.ma = self.mb = 0.
        self.prev_signal = None
        if not np.isfinite(rate_correction):
            raise ValueError("Expected finite relative correction")
        self.rate_correction = float(rate_correction)
        self.scatter = self.sum_squared_weights = 0.0
        self.pending = deque()
        self.turns = deque()
        self.previous = None
        self.speed = self.diff = self.rate = self.angle = 0.0
        self.correction = np.zeros(3)

    def push(self, native):
        if len(self.pending) >= 2:
            raise RuntimeError("Graph rotation queue overflow")
        self.pending.append((float(native[0]), Rotation.from_quat(native[4:])))

    def advance(self, pose, valid, impulse):
        if not self.pending or self.pending[0][0] != pose[0]:
            raise ValueError("Missing or unsynchronized graph rotation")
        t, ref = self.pending.popleft()
        r = Rotation.from_quat(pose[4:])
        if self.previous is None:
            self.pos = pose[1:4].copy()
        else:
            klt = self.turns.popleft() if self.turns else None
            t0, p0, last, prior, covered = self.previous
            dt = t - t0
            if dt <= 0.0:
                raise ValueError("Time must increase")
            magnitude = np.linalg.norm(impulse)
            if dt >= 1.0 or not valid or not covered or not np.isfinite(magnitude) or magnitude < 1e-6:
                self.rate = self.diff = self.speed = 0.0
                self.ma = self.mb = 0.
                self.prev_signal = None
                self.scatter = self.sum_squared_weights = 0.0
            else:
                up = impulse / magnitude
                # Express the graph increment in the pose frame. Static
                # rotations of either global coordinate system cancel.
                change = graph_yaw = klt_yaw = 0.0
                if klt is not None:
                    graph_error = last * prior.inv() * ref * r.inv()
                    klt_error = last * klt * r.inv()
                    graph_yaw = graph_error.as_rotvec() @ up
                    klt_yaw = klt_error.as_rotvec() @ up
                    if graph_yaw * klt_yaw > 0.0:
                        change = np.sign(klt_yaw) * min(abs(graph_yaw), abs(klt_yaw))
                obs = (graph_yaw, klt_yaw, dt) if klt is not None else None
                if self.mode == "pair" and obs is not None and self.prev_signal is not None:
                    g, v, duration = self.prev_signal
                    x, y = graph_yaw + g, klt_yaw + v
                    change = np.median([0.,x,y]) * dt/(dt + duration)
                self.prev_signal = obs
                beta = np.exp(-dt / 1.0)
                self.ma = beta*self.ma + (1.-beta)*graph_yaw/dt
                self.mb = beta*self.mb + (1.-beta)*klt_yaw/dt
                self.diff = beta * self.diff + (1 - beta) * change / dt
                self.scatter = beta * self.scatter + (1 - beta) * (change / dt)**2
                self.sum_squared_weights = beta**2 * self.sum_squared_weights + (1 - beta)**2
                self.rate = beta * self.rate + (1 - beta) * ((r * last.inv()).as_rotvec() @ up) / dt
                self.speed = beta * self.speed + (1 - beta) * np.linalg.norm(pose[1:4] - p0) / dt

                # The prior scales the filtered turn rate even on gentle bends.
                baseline = self.rate_correction * self.rate
                visual = np.median([0.,self.ma,self.mb]) if self.mode == "ewma" else self.diff
                residual = visual - baseline
                variance = max(0., self.scatter - self.diff**2) * self.sum_squared_weights
                scale = 0.005 * abs(self.rate)
                correction = baseline
                if scale > 1.e-12:
                    lateral = self.speed * abs(self.rate)
                    gate = self.rate**4 / (self.rate**4 + np.deg2rad(10.)**4)
                    gate *= lateral**2 / (lateral**2 + 0.5**2)
                    precision_weight = scale**2 / (scale**2 + variance)
                    # Cauchy influence on the excess over the prior, in rad/s.
                    bounded = residual / (1. + (residual / scale)**2)
                    correction += gate * precision_weight * bounded
                self.angle = np.clip(self.angle + dt * correction, -0.05, 0.05)
                self.correction = self.angle * up
            self.pos += Rotation.from_rotvec(self.correction).apply(pose[1:4] - p0)
        self.previous = t, pose[1:4].copy(), r, ref, valid
        return np.r_[t, self.pos, (Rotation.from_rotvec(self.correction) * r).as_quat()]
