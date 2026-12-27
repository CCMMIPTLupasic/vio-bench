"""Bottom-up camera translations at fixed gyro rotation. No velocity prior."""

import numpy as np


def norm(x):
    return np.linalg.norm(x, axis=-1)


def design(o, K, R):
    f = np.diag(K)[:2]
    c = K[:2, 2]
    q = np.c_[(o[:, :2] - c) / f, np.ones(len(o))] @ R.T
    v = o[:, 2:4] - c
    A = np.empty((len(o), 2, 3))
    A[:, :, :2] = np.diag(f)
    A[:, :, 2] = -v
    b = v * q[:, 2:] - q[:, :2] * f
    return A * o[:, 4, None, None], b


def local_vectors(o, A, b, side, offset, limit):
    # Each track gives a transverse translation at its own target bearing.
    # Bin the scaled, derotated vectors. Use actual member rays in the final refinement.
    cell = np.floor((o[:, :2] + offset) / side).astype(int) @ [1, 64]
    unique, idx, num = np.unique(cell, return_inverse=True, return_counts=True)
    modes = []
    for j in np.flatnonzero(num >= 3):
        ii = np.where(idx == j)[0]
        for _ in range(limit):
            if len(ii) < 3:
                break
            scale = A[ii, 0, 0]
            u = b[ii] / scale[:, None]
            e = norm(u[:, None] - u[None, :]) * np.minimum(
                scale[:, None], scale[None, :]
            )
            group = e[(1 / (1 + (e / 2) ** 2)).sum(1).argmax()] <= 2.5
            if group.sum() < 3:
                break
            g = ii[group]
            modes.append((o[g, :2].mean(0), A[g].mean(0), b[g].mean(0), len(g)))
            ii = ii[~group]
    return modes, idx, num


def candidates(o, K, R, side=80, offset=0, limit=2):
    A, b = design(o, K, R)
    modes, idx, num = local_vectors(o, A, b, side, offset, limit)
    empty = np.empty((0, 3))
    if len(modes) < 3:
        return empty, len(modes)
    xy, X, y, size = map(np.array, zip(*modes))
    left, right = np.triu_indices(len(modes), 1)
    ok = norm(xy[left] - xy[right]) >= 120
    if not ok.any():
        return empty, len(modes)
    a = np.concatenate([X[left[ok]], X[right[ok]]], 1)
    rhs = np.concatenate([y[left[ok]], y[right[ok]]], 1)
    at = a.transpose(0, 2, 1)
    cand = np.linalg.solve(at @ a + np.eye(3) * 1e-8, at @ rhs[:, :, None])[:, :, 0]
    cand = cand[norm(cand) < 2]
    if len(cand) == 0:
        return empty, len(modes)
    w = np.minimum(1, 6 / num[idx])
    E = norm(np.einsum("nij,mj->nmi", A, cand) - b[:, None])
    support = 1 / (1 + (E / 1.5) ** 2)
    result = []
    remain = np.ones(len(b))
    for _ in range(2):
        k = (support * (w * remain)[:, None]).sum(0).argmax()
        t = cand[k].copy()
        for _ in range(8):
            er = norm(A @ t - b)
            alpha = w * remain / (1 + (er / 1.5) ** 2)
            t = np.linalg.solve(
                np.einsum("nij,nik,n->jk", A, A, alpha) + np.eye(3) * 1e-10,
                np.einsum("nij,ni,n->j", A, b, alpha),
            )
        e = norm(A @ t - b)
        good = (e < 2.5) & (remain > 0)
        if good.sum() < 12 or len(np.unique(idx[good])) < 3:
            break
        if len(result) and norm(t - result[0]) < 0.04:
            break
        result.append(t)
        remain[e < 3.0] = 0
    # Once both hypotheses exist, remove the ordering bias from sequential fitting.
    if len(result) == 2:
        for _ in range(5):
            e = norm(np.einsum("nij,mj->nmi", A, np.array(result)) - b[:, None])
            label = e.argmin(1)
            updated = []
            for j in (0, 1):
                group = (label == j) & (e[:, j] < 2.5)
                if group.sum() < 12 or len(np.unique(idx[group])) < 3:
                    break
                alpha = w * group / (1 + (e[:, j] / 1.5) ** 2)
                updated.append(
                    np.linalg.solve(
                        np.einsum("nij,nik,n->jk", A, A, alpha) + np.eye(3) * 1e-10,
                        np.einsum("nij,ni,n->j", A, b, alpha),
                    )
                )
            if len(updated) < 2 or norm(updated[0] - updated[1]) < 0.04:
                break
            result = updated
    return np.array(result).reshape(-1, 3), len(modes)


def check(o, K, R, t):
    A, b = design(o, K, R)
    e = norm(np.einsum("nij,mj->nmi", A, t) - b[:, None, :])
    return np.log1p((e / 1.5) ** 2).mean(0)
