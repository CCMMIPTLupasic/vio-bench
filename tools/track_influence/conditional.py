"""Fixed-rotation experiments for frozen inputs and two-stream diagnostics."""

import numpy as np
from scipy.spatial.transform import Rotation

from .core import project_jacobian


def refine(X, uv, K, motion, C, weights, steps=7):
    """Optimize translation at the supplied rotation, C above pixel floor."""
    points = X @ motion[:3, :3].T
    t = motion[:3, 3].copy()
    precision = np.linalg.inv(2 * np.eye(2) + C)

    def evaluate(t):
        projected, J = project_jacobian(points, t, K)
        e = projected - uv
        sq = np.einsum("ni,nij,nj->n", e, precision, e)
        return weights @ (3 * np.log1p(sq / 4)), J, e, sq

    for _ in range(steps):
        cost, J, e, sq = evaluate(t)
        A = J.transpose(0, 2, 1) @ precision * (6 * weights / (4 + sq))[:, None, None]
        H = (A @ J).sum(0)
        dt = np.linalg.solve(
            H + np.diag(1e-7 * (1 + H.diagonal())), -np.einsum("nij,nj->i", A, e)
        )
        if np.linalg.norm(dt) < 1e-7:
            break
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
            try:
                new = evaluate(t + alpha * dt)[0]
            except ValueError:
                continue
            if new <= cost:
                t += alpha * dt
                break
        else:
            break
    T = motion.copy()
    T[:3, 3] = t
    return T


def combine(base, other, mode):
    """Uses two already estimated body streams only. Never uses the lever or GT."""
    base, other = np.asarray(base, dtype=float), np.asarray(other, dtype=float)
    if (
        base.shape != other.shape
        or base.ndim != 2
        or base.shape[1] != 8
        or not np.array_equal(base[:, 0], other[:, 0])
        or len(base) < 2
        or not np.isfinite(base).all()
        or not np.isfinite(other).all()
        or not np.all(np.diff(base[:, 0]) > 0)
    ):
        raise ValueError("Synchronized finite TUM poses required")

    arm = base.copy()
    d = np.diff(other[:, 1:4], axis=0)
    if mode == "length":
        original = np.diff(base[:, 1:4], axis=0)
        n = np.linalg.norm(original, axis=1)
        if np.min(n) <= 1e-10:
            raise ValueError("Undefined step direction")
        delta = original * (np.linalg.norm(d, axis=1) / n)[:, None]
    elif mode == "body":
        local = Rotation.from_quat(other[:-1, 4:8]).inv().apply(d)
        delta = Rotation.from_quat(base[:-1, 4:8]).apply(local)
    else:
        raise ValueError(mode)
    arm[1:, 1:4] = base[0, 1:4] + np.cumsum(delta, axis=0)
    return arm
