"""Consensus of graph and KLT yaw increments during sustained turns."""

from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation


class Robust:
    """Track increments in two world frames, before velocity-window optimization.

    Native poses enter on each push. The two corrected poses are consumed
    together when the triplet is complete. Keeping a copy prevents aliasing
    a still mutable graph buffer. No estimate earlier than t is revised.
    """

    def __init__(self, mode, factor=1.):
        self.factor=factor
        gain=1.
        self.mode=mode
        self.gain=gain
        self.scatter=0.
        self.neff=0.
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
                self.scatter=0.
                self.neff=0.
            else:
                up = impulse / magnitude
                # Express the graph increment in the pose frame. Static
                # rotations of either global coordinate system cancel.
                change = 0.0
                if klt is not None:
                    graph_error = last * prior.inv() * ref * r.inv()
                    klt_error = last * klt * r.inv()
                    graph_yaw = graph_error.as_rotvec() @ up
                    klt_yaw = klt_error.as_rotvec() @ up
                    if graph_yaw * klt_yaw > 0.0:
                        change = np.sign(klt_yaw) * min(abs(graph_yaw), abs(klt_yaw))
                beta = np.exp(-dt / 1.0)
                self.diff = beta * self.diff + (1 - beta) * change / dt
                self.scatter=beta*self.scatter+(1-beta)*(change/dt)**2
                self.neff=beta**2*self.neff+(1-beta)**2
                self.rate = beta * self.rate + (1 - beta) * ((r * last.inv()).as_rotvec() @ up) / dt
                self.speed = beta * self.speed + (1 - beta) * np.linalg.norm(pose[1:4] - p0) / dt

                # Empirical influence weights, not calibrated probabilities.
                scale = 0.005 * abs(self.rate)
                a = self.speed * abs(self.rate)
                weight = self.gain * self.rate**4 / (self.rate**4 + np.deg2rad(10.0)**4)
                weight *= a**2 / (a**2 + 0.5**2)
                if scale > 1.e-12:
                    noise2=max(0.,self.scatter-self.diff**2)*self.neff
                    z=self.diff/scale
                    v=noise2/scale**2
                    # Legacy Gaussian correction is z/(1+v) normalized by 0.005|omega|.
                    a=1./(1.+v)
                    c=self.factor
                    if self.mode=='clip':
                        influence=a*min(1.,c/max(abs(z)*a,1.e-10))
                    elif self.mode=='tanh':
                        x=z*a/c
                        influence=a*np.tanh(x)/x if abs(x)>1.e-10 else a
                    elif self.mode=='mixture':
                        # Additional common bias b~N(0,(3*scale)^2) with prior odds 1:4.
                        wide=1./(1.+v+9.)
                        log_odds=np.log(c)+.5*(np.log(wide/a)+(a-wide)*z*z)
                        p=1./(1.+np.exp(-np.clip(log_odds,-200.,200.)))
                        influence=a+p*(wide-a)
                    elif self.mode=='shrink':
                        influence=1./(1.+v+(z/c)**2)
                    elif self.mode=='floor':
                        # Shared error proportional to turn rate, independent of packet count.
                        influence=1./(1.+v+c*c)
                    else:raise ValueError(self.mode)
                    weight*=influence
                else:weight=0.
                self.angle = np.clip(self.angle + dt * weight * self.diff, -0.05, 0.05)
                self.correction = self.angle * up
            self.pos += Rotation.from_rotvec(self.correction).apply(pose[1:4] - p0)
        self.previous = t, pose[1:4].copy(), r, ref, valid
        return np.r_[t, self.pos, (Rotation.from_rotvec(self.correction) * r).as_quat()]
