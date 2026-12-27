"""Consensus of graph and KLT yaw increments during sustained turns."""

from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation


class Continuous:
    """Track increments in two world frames, before velocity-window optimization.

    Native poses enter on each push. The two corrected poses are consumed
    together when the triplet is complete. Keeping a copy prevents aliasing
    a still mutable graph buffer. No estimate earlier than t is revised.
    """

    def __init__(self, mode, k0=0., tau=5., scope='full'):
        self.scope=scope
        self.tau=tau
        self.k0=k0
        self.xy=self.xx=0.
        self.diag=[]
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
                self.xy=self.xx=0.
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
                # Angular velocity discrepancy m vs w accumulated over a longer
                # horizon. Regression is through the origin. No GT at run time.
                gamma=np.exp(-dt/self.tau)
                self.xy=gamma*self.xy+(1.-gamma)*self.diff*self.rate
                self.xx=gamma*self.xx+(1.-gamma)*self.rate**2
                slope=self.xy/(self.xx+np.deg2rad(3.)**2)
                noise2=max(0.,self.scatter-self.diff**2)*self.neff
                prior=self.k0*self.rate
                d=self.diff-prior
                if scale<=1.e-12:
                    response=0.
                else:
                    post=d*scale**2/(scale**2+noise2)
                    z=(slope-self.k0)/.005
                    if self.mode=='static':
                        response=prior
                    elif self.mode=='half':
                        response=prior+.5*post
                    elif self.mode=='local':
                        response=prior+post/(1+(d/scale)**2)
                    elif self.mode=='history':
                        response=prior+post/(1+z*z)
                    elif self.mode=='fault':
                        # Pr(normal | normalized gain), normal std 0.25%, common fault 1%
                        # prior odds of the broad mode 1:4. Guard against overconfident tails.
                        prob=1./(1.+.0625*np.exp(min(100.,1.875*z*z)))
                        response=prior+post*prob
                    elif self.mode=='blend':
                        response=prior+post/(1+z*z+(d/scale)**2)
                    else:raise ValueError(self.mode)
                self.diag.append([t,self.rate,self.speed,self.diff,noise2,slope,response,weight])
                # Fixed scale belongs to the underlying rotation. Apply it separately
                # from the gain for the residual, whose evidence is from visual channels.
                if self.scope=='full': alpha=1.
                elif self.scope=='lateral':alpha=a**2/(a**2+.5**2)
                elif self.scope=='turn':alpha=self.rate**4/(self.rate**4+np.deg2rad(10.)**4)
                elif self.scope=='same':alpha=weight
                else:raise ValueError
                self.angle=np.clip(self.angle+dt*(alpha*prior+weight*(response-prior)),-.05,.05)
                self.correction = self.angle * up
            self.pos += Rotation.from_rotvec(self.correction).apply(pose[1:4] - p0)
        self.previous = t, pose[1:4].copy(), r, ref, valid
        return np.r_[t, self.pos, (Rotation.from_rotvec(self.correction) * r).as_quat()]
