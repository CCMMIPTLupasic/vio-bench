"""Consensus of graph and KLT yaw increments during sustained turns."""

from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation


class Temporal:
    """Track increments in two world frames, before velocity-window optimization.

    Native poses enter on each push. The two corrected poses are consumed
    together when the triplet is complete. Keeping a copy prevents aliasing
    a still mutable graph buffer. No estimate earlier than t is revised.
    """

    def __init__(self, mode, tau=1.):
        self.mode=mode
        self.tau=tau
        self.mean=np.zeros(2)
        self.square=np.zeros((2,2))
        self.mass=self.sum2=0.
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
                self.mass=self.sum2=0.
                self.mean.fill(0.)
                self.square.fill(0.)
            else:
                up = impulse / magnitude
                # Express the graph increment in the pose frame. Static
                # rotations of either global coordinate system cancel.
                decay=np.exp(-dt/self.tau)
                beta=np.exp(-dt)
                self.mean*=decay
                self.square*=decay
                self.mass*=decay
                self.sum2*=decay**2
                if klt is not None:
                    graph_error = last * prior.inv() * ref * r.inv()
                    klt_error = last * klt * r.inv()
                    v=np.array([graph_error.as_rotvec() @ up,klt_error.as_rotvec() @ up])/dt
                    self.mean+=(1.-decay)*v
                    self.square+=(1.-decay)*np.outer(v,v)
                    self.mass+=1.-decay
                    self.sum2+=(1.-decay)**2
                x,y=self.mean
                self.diff=0.
                if self.mode=='before':
                    if x*y>0:self.diff=np.sign(x)*min(abs(x),abs(y))
                elif self.mode=='graph':
                    self.diff=x
                elif self.mode=='soft':
                    # Use P(KLT agrees with the sign of graph) from a Gaussian approximation.
                    from scipy.special import ndtr
                    if self.mass>1.e-6:
                        sy=np.sqrt(max(0., self.mass*self.square[1,1]-y*y)*self.sum2)/self.mass
                        self.diff=x*ndtr(np.sign(x)*y/max(1.e-8,sy))
                elif self.mode=='projection':
                    self.diff=.5*(abs(x+y)-abs(x-y))*np.sign(x) if x*y>0 else 0.
                else:raise ValueError(self.mode)
                self.rate = beta * self.rate + (1 - beta) * ((r * last.inv()).as_rotvec() @ up) / dt
                self.speed = beta * self.speed + (1 - beta) * np.linalg.norm(pose[1:4] - p0) / dt

                # Empirical influence weights, not calibrated probabilities.
                scale = 0.005 * abs(self.rate)
                a = self.speed * abs(self.rate)
                weight = 0.5 * self.rate**4 / (self.rate**4 + np.deg2rad(10.0)**4)
                weight *= a**2 / (a**2 + 0.5**2)
                if scale > 0.0:
                    weight *= (scale / np.hypot(self.diff, scale))**2
                self.angle = np.clip(self.angle + dt * weight * self.diff, -0.05, 0.05)
                self.correction = self.angle * up
            self.pos += Rotation.from_rotvec(self.correction).apply(pose[1:4] - p0)
        self.previous = t, pose[1:4].copy(), r, ref, valid
        return np.r_[t, self.pos, (Rotation.from_rotvec(self.correction) * r).as_quat()]
