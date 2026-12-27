"""Soft spatial support for multiple camera translations, conditioned on relative rotation."""

from dataclasses import dataclass
from scipy.special import logsumexp
import numpy as np
from scipy.fft import rfftn, irfftn
from scipy.spatial import cKDTree
import cv2


def cloud(image, depth, K, stride=3):
    """Depth in metres^-1 at image pixel (u*stride,v*stride)."""
    if (
        image.ndim != 2
        or depth.ndim != 2
        or stride < 1
        or (depth.shape[1] - 1) * stride >= image.shape[1]
        or (depth.shape[0] - 1) * stride >= image.shape[0]
    ):
        raise ValueError("Expected grayscale image and compatible inverse depth grid")
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = 1.0 / depth[v, u]
    uv = np.c_[u, v] * stride
    ray = (uv - K[:2, 2]) / np.diag(K)[:2]
    xyz = np.c_[ray * z[:, None], z]
    cells = (uv[:, 0] * 6 // image.shape[1]) + 6 * (uv[:, 1] * 4 // image.shape[0])
    c = cv2.GaussianBlur(image, (5, 5), 1.0)[uv[:, 1], uv[:, 0]].astype(float)
    return xyz, c, cells


def peaks(a, b, cell=0.04):
    # Zero borders keep wrapping out of the admissible translation range.
    shape = np.array([96, 72, 96])

    def grid(x):
        idx = np.rint(x / cell).astype(int) + [48, 36, 16]
        idx = idx[((idx >= 10) & (idx < shape - 10)).all(1)]
        flat = np.ravel_multi_index(idx.T, shape)
        occ = np.bincount(flat, minlength=np.prod(shape)).reshape(shape)
        return rfftn(np.minimum(occ, 3).astype("f"))

    prod = grid(a) * np.conj(grid(b))
    corr = irfftn(prod / np.maximum(np.abs(prod), 1.0) ** 0.55, s=shape)
    axis = np.arange(-17, 18)
    C = corr[np.ix_(axis, axis, axis)].copy()
    out = []
    for _ in range(4):
        idx = np.array(np.unravel_index(C.argmax(), C.shape))
        out.append(axis[idx] * cell)
        C[tuple(slice(max(0, i - 2), i + 3) for i in idx)] = -np.inf
    return np.array(out)


def candidates(prev, curr, R):
    A, ca, ga = prev
    B, cb, gb = curr
    if min(len(A), len(B)) < 32:
        return np.zeros((4, 4))
    B = np.einsum("ij,kj->ki", R, B)
    seeds = peaks(A, B)

    def side(x, c, g):
        stride = max(1, len(x) // 900)
        return cKDTree(x), x, c, g[::stride], x[::stride], c[::stride]

    left, right = side(A, ca, ga), side(B, cb, gb)

    def links(src, tgt, T, sign, sd):
        tree, x, color, *_ = tgt
        cells, p, v = src[-3:]
        d, j = tree.query(p + sign * T, distance_upper_bound=sd * 3.0)
        j = np.minimum(j, len(x) - 1)
        w = (1 / (1 + (d / sd) ** 2)) ** 2 / (1.0 + ((v - color[j]) / 35.0) ** 2)
        sums = np.bincount(cells, w, minlength=24)
        w = w / (3.0 + sums[cells])
        return w, sign * (x[j] - p)

    estimates = []
    scores = []
    for t in seeds:
        for sigma in [0.045, 0.03, 0.021, 0.018]:
            u, uv = links(right, left, t, 1, sigma)
            v, vu = links(left, right, t, -1, sigma)
            weight = u.sum() + v.sum()
            if weight < 1.0e-6:
                break
            t = ((uv * u[:, None]).sum(0) + (vu * v[:, None]).sum(0)) / weight
        estimates.append(t)
        scores.append(weight)
    return np.column_stack([estimates, scores])


@dataclass
class _Step:
    bank: np.ndarray
    frame: np.ndarray
    dt: float
    mid: float
    velocity: np.ndarray
    logits: np.ndarray
    forward: np.ndarray
    incoming: dict


class DepthMotion:
    """Streaming hypothesis filter for camera-centre displacements.

    Call push once per adjacent pair in order. Supply relative rotation R_prev_cur
    and four rows from candidates(). Optional length is (metres, inverse std)
    from short_scale.measure. Results are (pair index, row), or None during
    warmup. Row holds translation in the earlier camera and a flattened 3x3
    heuristic whitening matrix. A zero matrix means no direct measurement.
    Use flush() only at end of stream. No trajectory length or positions needed.
    """

    def __init__(self, lag=0, bridge=True):
        if lag not in (0, 1, 2, 3):
            raise ValueError("Expected 0 to 3 frames of lookahead")
        self.lag = lag
        self.bridge = bridge
        self.frame = np.eye(3)
        self.steps = {}
        self.n = self.next_output = 0
        self.last = None
        self.finished = False
        self.last_mixture = None

    def push(self, t0, t1, R, bank, length=None):
        if self.finished or (self.last is not None and t0 != self.last):
            raise ValueError("Expected consecutive pairs from one stream")
        dt = t1 - t0
        bank = np.array(bank, dtype=float, copy=True)
        if not (
            np.isfinite(dt)
            and dt > 0
            and bank.shape == (4, 4)
            and np.isfinite(bank).all()
            and (bank[:, 3] >= 0).all()
        ):
            raise ValueError("Invalid pair duration or motion candidates")
        R = np.asarray(R, dtype=float)
        if R.shape != (3, 3) or not np.isfinite(R).all():
            raise ValueError("Invalid rotation")
        v = (bank[:, :3] / dt) @ self.frame.T
        mid = t0 + 0.5 * dt
        scores = bank[:, 3]
        logits = (scores - scores.max()) * 0.55
        # Avoid counting a cluster of duplicate peaks as independent support.
        logits -= logsumexp(
            -np.sum((v[:, None] - v[None, :]) ** 2, axis=2) / (0.15**2), axis=1
        )
        if length is not None:
            d, w = length
            if not (np.isfinite([d, w]).all() and d >= 0 and w >= 0):
                raise ValueError("Invalid short-track measurement")
            if w > 0:
                z = (np.linalg.norm(bank[:, :3], axis=1) - d) * w
                logits -= 2.5 * np.log1p(z * z / 4.0)
                logits -= logits.max()
        logits[scores <= 0] = -np.inf
        i = self.n
        terms = [np.full(4, -2.0 * i if i < 4 else -np.inf)]
        incoming = {}
        for j in range(max(i - 4, 0), i):
            prev = self.steps[j]
            d2 = ((v[None] - prev.velocity[:, None]) ** 2).sum(2)
            trans = -3 * np.log1p(
                d2 / (3 * (0.075**2 + (0.18 * (mid - prev.mid)) ** 2))
            ) - 2.0 * (i - j - 1)
            incoming[j] = trans
            terms.append(logsumexp(prev.forward[:, None] + trans, axis=0))
        forward = logits + logsumexp(terms, axis=0)
        if not np.any(np.isfinite(forward)):
            forward = logits
        self.steps[i] = _Step(bank, self.frame, dt, mid, v, logits, forward, incoming)
        self.frame = self.frame @ R
        self.n += 1
        self.last = t1
        if self.n > self.lag:
            return self._emit()

    def flush(self):
        self.finished = True
        return [self._emit() for _ in range(self.n - self.next_output)]

    def _emit(self):
        i = self.next_output
        end = self.n - 1
        step = self.steps[i]
        future = {}
        for j in range(end, i - 1, -1):
            terms = [np.full(4, -2.0 * (end - j))]
            for k in range(j + 1, end + 1):
                nxt = self.steps[k]
                terms.append(
                    logsumexp(nxt.incoming[j] + nxt.logits + future[k], axis=1)
                )
            future[j] = logsumexp(terms, axis=0)
        masses = [step.forward + future[i]]
        values = [step.bank[:, :3]]
        if self.bridge:
            # Paths skipping i contribute an interpolated velocity. If there is
            # no later match yet, they carry the last observed velocity forward.
            for j in range(max(0, i - 3), i):
                prev = self.steps[j]
                for k in range(i + 1, min(end, j + 4) + 1):
                    nxt = self.steps[k]
                    prob = (
                        prev.forward[:, None] + nxt.incoming[j] + nxt.logits + future[k]
                    )
                    alpha = (step.mid - prev.mid) / (nxt.mid - prev.mid)
                    u = (1.0 - alpha) * prev.velocity[
                        :, None, :
                    ] + alpha * nxt.velocity[None, :, :]
                    masses.append(prob.ravel())
                    values.append((u.reshape(-1, 3) @ step.frame) * step.dt)
                if end - j <= 3 or not any(
                    np.isfinite(self.steps[k].logits).any() for k in range(i, end + 1)
                ):
                    masses.append(prev.forward - 2.0 * (end - j))
                    values.append((prev.velocity @ step.frame) * step.dt)
        logw = np.concatenate(masses)
        modes = np.vstack(values)
        self.next_output += 1
        self.steps.pop(i - 4, None)
        self.last_mixture = None
        if not np.isfinite(logw).any():
            return i, np.zeros(12)
        w = np.exp(logw - logsumexp(logw))
        self.last_mixture = modes, w
        mu = w @ modes
        diff = modes - mu
        C = (diff.T * w) @ diff + np.eye(3) * 0.022**2
        score = step.bank[:, 3].max()
        W = np.linalg.inv(np.linalg.cholesky(C)) * score / (score + 4.0)
        return i, np.r_[mu, W.ravel()]


def forward_seed(delta, length):
    """Optional ground-vehicle prior for a forward-facing camera, no reversing.

    Blend displacement with the optical-axis model according to relative
    precision of the independent short-track length. The 20% axial model
    spread is a heuristic. This is only an initializer, not another factor.
    """
    d, w = length
    axial = np.array([0.0, 0.0, d])
    gain = (0.2 * d * w) ** 2
    return (np.asarray(delta) + gain * axial) / (1.0 + gain)
