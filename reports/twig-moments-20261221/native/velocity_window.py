"""A causal three-second window for metric steps, angular corrections and velocity.

One node represents two frames. Its variables are a left rotation increment in
world coordinates, a fractional correction to the packet distance and an additive
world velocity error. The common variables are apparent gravity and two body
biases. Bias estimates are local nuisance variables, never exported as calibration.
"""
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.spatial.transform import Rotation

from .gravity_window import ForceIntegral, GravityWindow, cap


def _skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _mul(a, b):
    return np.einsum("ij,jk->ik", a, b)


def _mv(a, b):
    return np.einsum("ij,j->i", a, b)


def _prior(covariance, gain):
    """Project the 10D posterior onto mean rotation and relative length.

    The gain uncertainty is an empirical proxy. Bound the effective length SD
    to [0.0075, 0.12] and preserve its correlations with the rotation.
    """
    if covariance is None:
        return np.diag([.003**2 + .002**2] * 3 + [.12**2])
    proj = np.zeros((4, 10))
    proj[:3, :3] = np.eye(3) * .5
    proj[:3, 3:6] = np.eye(3) * .25
    proj[3, 9] = 1.
    C = _mul(_mul(proj, covariance), proj.T)
    sigma = np.sqrt(max(1.e-15, C[3, 3]))
    sd = .03 * np.clip(sigma / max(.3, gain) / .012, .5, 2.)**2
    factors = np.array([2., 2., 2., sd / sigma])
    C *= np.outer(factors, factors)
    C[:3, :3] += np.eye(3) * .003**2
    return C


@dataclass(frozen=True)
class ScaleEvidence:
    """Two log scale estimates for one completed packet, before tilt updates."""

    gain_log: float
    reference: float

    @classmethod
    def measure(cls, gain, graph_length, corrected_length, covariance):
        if (covariance is None or graph_length <= .05 or gain <= 0.
                or not np.isfinite([gain, graph_length, corrected_length, covariance[9, 9]]).all()
                or covariance[9, 9] < 0.):
            return None
        x = float(np.clip(np.log(gain), -.25, .25))
        ratio = max(1.e-5, corrected_length) / graph_length
        y = float(np.clip(np.log(ratio), -.25, .25))
        return cls(x, .5 * (x + y))

    def constrain(self, previous, normal, rhs):
        """Add (s_next - s_prev + change in reference)^2 / variance."""
        weight = 1. / (.015**2 + (self.gain_log - previous.gain_log)**2)
        change = self.reference - previous.reference
        normal[3, 3] += weight
        normal[10, 10] += weight
        normal[3, 10] -= weight
        normal[10, 3] -= weight
        rhs[3] += weight * change
        rhs[10] -= weight * change


@dataclass
class _Node:
    time: float
    rotation: Rotation
    gyro: Rotation
    velocity: np.ndarray
    force_mean: np.ndarray
    normal: np.ndarray
    scale: Optional[ScaleEvidence] = None
    stereo: tuple = (0., 0.)
    scale_column: object = None


def _node(t, q, gyro, velocity, force_mean, covariance, gain):
    # dv + [v]x dtheta - v * s = 0, up to visual translation error.
    L = np.column_stack((_skew(velocity), -velocity, np.eye(3)))
    H = _mul(L.T, L) / (.02**2 + .002**2 * np.dot(velocity, velocity))
    precision = np.linalg.inv(_prior(covariance, gain))
    H[:4, :4] += precision
    return _Node(t, q, gyro, velocity, force_mean, H, scale_column=precision[:, 3])


def _pair(left, right):
    dt = right.time - left.time
    a, b = left.rotation, right.rotation
    mid = (a * Rotation.from_rotvec(.5 * (a.inv() * b).as_rotvec())).as_matrix()
    rate = (a * left.gyro.inv() * right.gyro * b.inv()).as_rotvec()
    change = right.force_mean - left.force_mean
    # [x_left, x_right, up, accel_bias, gyro_bias]
    J = np.zeros((6, 23))
    J[:3, :3] = -np.eye(3)
    J[:3, 7:10] = np.eye(3)
    J[:3, 20:] = mid * dt
    J[3:, :3] = J[3:, 7:10] = .5 * _skew(change)
    J[3:, 4:7] = -np.eye(3)
    J[3:, 11:14] = np.eye(3)
    J[3:, 14:17] = np.eye(3) * dt
    J[3:, 17:20] = mid * dt
    target = np.concatenate((rate, change - (right.velocity - left.velocity)))
    W = J.T.copy()
    W[:, :3] /= .0015**2
    W[:, 3:] /= .12**2 * dt
    normal, rhs = _mul(W, J), _mv(W, target)
    if left.scale is not None and right.scale is not None:
        right.scale.constrain(left.scale, normal, rhs)
    return normal, rhs


# Lower band of a block tridiagonal matrix with seven unknowns per node.
_ROW, _COL = np.tril_indices(7)
_LROW, _LCOL = np.indices((7, 7)).reshape(2, -1)
_SHARED = np.diag(np.repeat([1.e-6, .15**-2, .003**-2], 3))


def _solve(nodes, pairs, means=None):
    """Eliminate the local states before solving the shared 9 x 9 system."""
    n = len(nodes)
    A = np.stack([h for h, _ in pairs])
    b = np.stack([r for _, r in pairs])
    diag = np.stack([node.normal for node in nodes])
    diag[:-1] += A[:, :7, :7]
    diag[1:] += A[:, 7:14, 7:14]
    lower = A[:, 7:14, :7]
    U = np.zeros((n, 7, 10))
    U[:-1, :, :9] += A[:, :7, 14:]
    U[1:, :, :9] += A[:, 7:14, 14:]
    U[:-1, :, 9] += b[:, :7]
    U[1:, :, 9] += b[:, 7:14]
    if means is not None:
        # Change only the mean of [rotation increments, fractional scale].
        U[:, :4, 9] += np.stack([u.scale_column * mu for u, mu in zip(nodes, means)])
    U = U.reshape(7*n, 10)
    shared = A[:, 14:, 14:].sum(0) + _SHARED
    rhs = b[:, 14:].sum(0)
    band = np.zeros((14, 7*n))
    col = 7 * np.arange(n)
    band[(_ROW-_COL)[:, None], _COL[:, None]+col] = diag[:, _ROW, _COL].T
    band[(7+_LROW-_LCOL)[:, None], _LCOL[:, None]+col[:-1]] = lower[:, _LROW, _LCOL].T
    chol = cholesky_banded(band, lower=True)
    X = cho_solve_banded((chol, True), U)
    reduced = _mul(U[:, :9].T, X)
    bias = np.linalg.solve(shared - reduced[:, :9], rhs - reduced[:, 9])
    return (X[:, 9] - _mv(X[:, :9], bias)).reshape(n, 7)


@dataclass
class _Step:
    displacement: np.ndarray
    total: float
    count: int = 1
    limit: float = .10

    def revise(self, sample):
        old = np.clip(self.total / self.count, -self.limit, self.limit)
        self.total += sample
        self.count += 1
        new = np.clip(self.total / self.count, -self.limit, self.limit)
        return (new - old) * self.displacement


class VelocityWindow:
    """Emit immutable endpoint poses while revising four recent displacements."""

    def __init__(self, stamps, force, *, observer=False):
        self.stereo_cue = (0., 0.)
        self.scale_motion = None
        self.require_motion = False
        self.current_limit = .10
        self.gravity = GravityWindow(stamps, force, observer=observer)
        self.acc = ForceIntegral(stamps, force)
        self.nodes = deque()
        self.pairs = deque()
        self.recent = deque(maxlen=4)
        self.previous = None
        self.rotation = np.zeros(3)
        self.pending = []

    @property
    def impulse(self):
        return self.gravity.acc.impulse

    def enable_acceleration_gate(self, threshold):
        from .motion_scale import MotionScale
        if not np.isfinite(threshold) or threshold <= 0.:
            raise ValueError("Expected positive motion gate threshold")
        self.scale_motion = MotionScale()
        self.scale_threshold = threshold

    def _anchor(self, row):
        self.previous = row.copy()
        self.second = self.acc.second.copy()

    def _estimate(self, row, gain, covariance, evidence):
        self.current_limit = .10
        dt = row[0] - self.previous[0]
        middle, gyro, valid = self.pending[0]
        if not valid or self.previous[0] < self.acc.times[0] or dt >= 1.:
            if self.scale_motion is not None:
                self.enable_acceleration_gate(self.scale_threshold)
            self.nodes.clear()
            self.pairs.clear()
            self.recent.clear()
            return np.zeros((1, 7))
        node = _node(self.previous[0] + .5 * dt, Rotation.from_quat(middle[4:]),
                     Rotation.from_quat(gyro), (row[1:4] - self.previous[1:4]) / dt,
                     (self.acc.second - self.second) / dt, covariance, gain)
        node.scale = evidence
        if self.nodes:
            self.pairs.append(_pair(self.nodes[-1], node))
        node.stereo = self.stereo_cue
        self.nodes.append(node)
        while self.nodes[0].time < node.time - 3.:
            self.nodes.popleft()
            self.pairs.popleft()
        if len(self.nodes) < 3:
            return np.zeros((len(self.nodes), 7))
        if self.scale_motion is not None:
            from .metric_stereo import supported
            bias = self.scale_motion.update(self.nodes)
            means = [supported(*n.stereo, bias, self.scale_threshold, self.require_motion)
                     for n in self.nodes]
            self.current_limit = max(.10, abs(means[-1]))
            return _solve(self.nodes, self.pairs, means)
        return _solve(self.nodes, self.pairs)

    def advance(self, pose, gyro, valid, gain=1., covariance=None, *, evidence=None, flush=False):
        row = self.gravity.advance(pose, gyro, valid)
        self.acc.advance(row[0], Rotation.from_quat(row[4:]))
        if self.previous is None:
            self._anchor(row)
            self.position = row[1:4].copy()
            return [row]
        self.pending.append((row, gyro, valid))
        if flush:
            result = row.copy()
            rot = Rotation.from_rotvec(self.rotation)
            result[1:4] = self.position + rot.apply(row[1:4] - self.previous[1:4])
            result[4:] = (rot * Rotation.from_quat(row[4:])).as_quat()
            self.pending.clear()
            return [result]
        if len(self.pending) < 2:
            return []
        path = self._estimate(row, gain, covariance, evidence)
        angle = cap(path[-1, :3], .02)
        scale = path[-1, 3]
        # A previous packet can affect this endpoint, never a previously returned array.
        for item, new in zip(reversed(self.recent), path[-2::-1]):
            self.position += item.revise(new[3])
        middle = self.pending[0][0]
        q = Rotation.from_rotvec(angle)
        half = Rotation.from_rotvec(.5 * (self.rotation + angle))
        step1 = half.apply(middle[1:4] - self.previous[1:4])
        step2 = q.apply(row[1:4] - middle[1:4])
        self.recent.append(_Step(step1 + step2, scale, limit=self.current_limit))
        self._anchor(row)
        self.rotation = angle
        out = []
        for source, step in ((middle, step1), (row, step2)):
            self.position += (1. + np.clip(scale, -self.current_limit, self.current_limit)) * step
            result = source.copy()
            result[1:4] = self.position
            result[4:] = (q * Rotation.from_quat(source[4:])).as_quat()
            out.append(result)
        self.pending.clear()
        return out
