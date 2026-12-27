"""One or two translation hypotheses at fixed gyro rotation. No reference or semantic labels."""

import numpy as np
from dataclasses import dataclass


def norm(v):
    return np.linalg.norm(v, axis=-1)


@dataclass
class Fit:
    t: np.ndarray
    mass: np.ndarray
    gain: float
    validation: np.ndarray
    label: np.ndarray
    train: np.ndarray
    support: np.ndarray
    spread: np.ndarray
    single: np.ndarray


def design(o, K, R, fb):
    f = np.diag(K)[:2]
    c = K[:2, 2]
    q = np.c_[(o[:, :2] - c) / f, np.ones(len(o))] @ R.T
    v = o[:, 2:4] - c
    A = np.empty((len(o), 2, 3))
    A[:, :, :2] = np.diag(f)
    A[:, :, 2] = -v
    A *= o[:, 4, None, None]
    b = v * q[:, 2:] - q[:, :2] * f
    # Propagate 0.5 px disparity uncertainty along parallax, first-order at measured flow.
    u = b / np.maximum(norm(b)[:, None], 1.0e-9)
    s = 0.5 * norm(b) / (fb * o[:, 4])
    W = (
        np.eye(2)
        - (1 - 1 / np.sqrt(1 + s * s))[:, None, None] * u[:, :, None] * u[:, None, :]
    )
    return W @ A, (W @ b[..., None])[..., 0]


def loss(A, b, ts):
    e = np.einsum("nij,mj->nmi", A, ts) - b[:, None]
    return np.einsum("nmi,nmi->nm", e, e)


def density(e2):
    return (1 + e2 / 4) ** -3 / (2 * np.pi)


def posterior(A, b, t, weights):
    e = loss(A, b, t)
    p = np.column_stack([density(e), np.full(len(b), 1.0 / 6400)]) * weights
    L = p.sum(axis=1)
    return p / L[:, None], np.log(L), e


def refine(A, b, t, iters=9):
    mass = np.r_[np.full(len(t), 0.9 / len(t)), 0.1]
    H = A.transpose(0, 2, 1) @ A
    h = (A.transpose(0, 2, 1) @ b[:, :, None])[:, :, 0]
    for _ in range(iters):
        z, _, e = posterior(A, b, t, mass)
        mass = (1 + z.sum(0)) / (len(b) + len(mass))
        w = z[:, :-1] / (4 + e)
        M = np.einsum("ni,njk->ijk", w, H)
        rhs = w.T @ h
        t = np.linalg.solve(M + 1.0e-8 * np.eye(3), rhs[:, :, None])[:, :, 0]
    return t, mass


def membership(A, b, t, mass):
    post, ll, e = posterior(A, b, t, mass)
    k = post[:, :-1].argmax(1)
    best = post[np.arange(len(k)), k]
    ok = (best >= 0.8) & (e.min(axis=1) < 9)
    return np.where(ok, k, -1), ll


def fit(o, K, R, fb, seed=17, keep_supported=False):
    if len(o) < 30:
        return None
    # Keep nearby duplicates in one fold. Validation used only for model choice.
    blocks = np.floor(o[:, :2] / 16).astype(int) @ [1, 64]
    u, rev = np.unique(blocks, return_inverse=True)
    rng = np.random.default_rng(seed)
    train = (rng.permutation(len(u)) % 3 != 0)[rev]
    if train.sum() < 16 or (~train).sum() < 8:
        return None
    X, y = design(o, K, R, fb)
    A, b = X[train], y[train]
    ids = rng.integers(len(b), size=(96, 3))
    M = (A.transpose(0, 2, 1) @ A)[ids].sum(1)
    rhs = (A.transpose(0, 2, 1) @ b[:, :, None])[ids].sum(1)
    cand = np.vstack(
        [np.zeros(3), np.linalg.solve(M + np.eye(3) * 1.0e-6, rhs)[:, :, 0]]
    )
    prob = density(loss(A, b, cand))
    first = np.log(0.90 * prob + 0.1 / 6400).sum(0).argmax()
    one = refine(A, b, cand[[first]])
    p1 = density(loss(A, b, one[0]))
    second = np.log(0.45 * (p1 + prob) + 0.1 / 6400).sum(0).argmax()
    two = refine(A, b, np.vstack([one[0], cand[second]]))
    _, l1 = membership(X[~train], y[~train], *one)
    labels, l2 = membership(X[~train], y[~train], *two)
    gain = (l2 - l1).sum()
    valid = np.array([(labels == i).sum() for i in [0, 1]])
    split = gain > 2 * np.log(len(labels)) and valid.min() >= 5
    t, mass = two if split else one
    label, _ = membership(X, y, t, mass)
    # Follow-up: qualify each component separately. The rejected group's
    # tracks remain unassigned, rather than returning to a poor single fit.
    if (
        keep_supported
        and not split
        and gain > 2 * np.log(len(labels))
        and valid.max() >= 5
    ):
        j = int(valid.argmax())
        assigned, _ = membership(X, y, *two)
        label = np.where(assigned == j, 0, -1)
        t = two[0][[j]]
        mass = np.array([two[1][j], 1.0 - two[1][j]])
    # Summaries below use the original training-only fit.
    support = np.array([(label == i).sum() for i in range(len(t))])
    cells = (o[:, :2] // [80, 80]).astype(int) @ [1, 8]
    spread = np.array([len(np.unique(cells[label == i])) for i in range(len(t))])
    return Fit(t, mass[:-1], gain, valid, label, train, support, spread, one[0][0])


def prediction(o, K, R, fb, t):
    A, b = design(o, K, R, fb)
    return np.sqrt(loss(A, b, t))
