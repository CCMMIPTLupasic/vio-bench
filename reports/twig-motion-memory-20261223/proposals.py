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
