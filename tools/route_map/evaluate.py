"""GT is used only here, after the pose estimates have been written."""

import numpy as np
from scipy.spatial.transform import Rotation


def sensor(body, lever):
    return body[:, :3] + Rotation.from_quat(body[:, 3:7]).apply(lever)


def align(x, y):
    a = x.mean(0)
    b = y.mean(0)
    u, _, v = np.linalg.svd(np.einsum("ni,nj->ij", x - a, y - b))
    u[:, -1] *= np.sign(np.linalg.det(u @ v))
    return u @ v, b - a @ (u @ v)


def rmse(e):
    return np.sqrt(np.mean(np.asarray(e) ** 2))


def matched(gt, t, limit=0.08):
    k = t.searchsorted(gt[:, 0])
    i = np.clip(k - 1, 0, len(t) - 1)
    j = np.clip(k, 0, len(t) - 1)
    nearest = np.where(abs(t[i] - gt[:, 0]) <= abs(t[j] - gt[:, 0]), i, j)
    delta = abs(t[nearest] - gt[:, 0])
    order = np.argsort(delta, kind="stable")
    ids, sub = np.unique(nearest[order], return_index=True)
    loc = order[sub]
    keep = delta[loc] < limit
    return ids[keep], gt[loc[keep], 1:4]


def get_align(name):
    z = np.load(name + "_cam.npz")
    gt = z["gt"]
    lever = z["lever"]
    tr = np.loadtxt(name + "_balancedpace.txt")[:, :8]
    ids, y = matched(gt, tr[:, 0])
    use = ids < int(0.4 * len(tr))
    R, b = align(sensor(tr[ids[use], 1:], lever), y[use])
    return tr, gt, lever, R, b
