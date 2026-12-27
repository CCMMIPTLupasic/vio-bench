import numpy as np, cv2, csv
from scipy.spatial import cKDTree

# Diagnostic polygons from the 15 Dec FoMo analysis, used after all predictions.
POLYGONS = {
    769: [
        [150, 405],
        [226, 301],
        [268, 260],
        [289, 236],
        [340, 235],
        [353, 209],
        [381, 211],
        [392, 202],
        [406, 213],
        [444, 209],
        [466, 229],
        [494, 229],
        [642, 342],
        [642, 405],
    ],
    805: [
        [154, 405],
        [221, 298],
        [268, 263],
        [301, 232],
        [339, 232],
        [346, 209],
        [361, 209],
        [368, 200],
        [381, 211],
        [413, 212],
        [434, 229],
        [469, 231],
        [641, 346],
        [641, 405],
    ],
}


def save(name, rows):
    with open(name + ".csv", "w") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rays(o, K, R):
    return np.c_[(o[:, :2] - K[:2, 2]) / np.diag(K)[:2], np.ones(len(o))] @ R.T


def project(o, K, R, t):
    v = rays(o, K, R) + t * o[:, 4, None]
    return v[:, :2] / v[:, 2:] * np.diag(K)[:2] + K[:2, 2]


def fit(o, K, R, init=None):
    src = rays(o, K, R)
    f = np.diag(K)[:2]
    v = o[:, 2:4] - K[:2, 2]
    A = np.empty((len(o), 2, 3))
    A[:, :, :2] = np.diag(f)
    A[:, :, 2] = -v
    y = v * src[:, 2:] - src[:, :2] * f
    A *= o[:, 4, None, None]
    t = np.zeros(3) if init is None else init.copy()
    for _ in range(12):
        e = norm(A @ t - y)
        w = 1 / (1 + (e / 1.5) ** 2)
        t = np.linalg.solve(
            np.einsum("nij,nik,n->jk", A, A, w), np.einsum("nij,ni,n->j", A, y, w)
        )
    return t
