import numpy as np
def points3d(p, d, K, fB):
    rays = np.column_stack(
        ((p[:, 0] - K[0, 2]) / K[0, 0], (p[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(p)))
    )
    return rays * (fB / d[:, None])

def fixed_rotation(p, q, d, K, fB, R, bias=1.5):
    """Two-point translation hypotheses with known rotation and metric stereo depths."""
    valid = np.isfinite(d) & (d > 2) & (d < 96) & (d + bias > 1.0)
    if valid.sum() < 8 or R is None:
        return None, 0
    X = points3d(p[valid], d[valid] + bias, K, fB) @ R.T
    rays = (q[valid] - K[:2, 2]) / K[0, 0]
    A = np.zeros((len(X), 2, 3))
    A[:, 0, 0] = 1
    A[:, 1, 1] = 1
    A[:, :, 2] = -rays
    y = rays * X[:, 2:] - X[:, :2]
    rng = np.random.default_rng(123)
    pairs = rng.integers(0, len(X), size=(96, 2))
    Ap = A[pairs].reshape(-1, 4, 3)
    yp = y[pairs].reshape(-1, 4, 1)
    trans = np.linalg.pinv(Ap) @ yp
    # Each sample is equally weighted during robust consensus.
    z = X[None, :, 2] + trans[:, 2, :]
    residual = (
        np.linalg.norm(np.einsum("nij,kj->kni", A, trans[:, :, 0]) - y, axis=2)
        * K[0, 0]
        / np.maximum(z, 0.1)
    )
    loss = np.minimum(residual, 2.0).sum(1)
    t = trans[np.argmin(loss)].reshape(3)
    for _ in range(4):
        z = np.maximum(0.1, X[:, 2] + t[2])
        error = np.linalg.norm(A @ t - y, axis=1) * K[0, 0] / z
        good = error < 3
        if good.sum() < 8:
            return None, 0
        weights = np.sqrt(np.minimum(1, 0.8 / error.clip(0.01))) * good / z
        t = np.linalg.lstsq(
            (A * weights[:, None, None]).reshape(-1, 3),
            (y * weights[:, None]).ravel(),
            rcond=None,
        )[0]
    T = np.eye(4)
    T[:3, :3] = R.T
    T[:3, 3] = -R.T @ t
    return T, int(good.sum())

