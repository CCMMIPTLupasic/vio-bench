"""CPU keyframe map. All transforms are camera/body to world, distances in metres."""

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation


def frames_to_camera(tum, T):
    R = Rotation.from_quat(tum[:, 4:8]).as_matrix()
    return R @ T[:3, :3], tum[:, 1:4] + R @ T[:3, 3]


def camera_to_body(R, c, T):
    B = R @ T[:3, :3].T
    return np.r_[c - B @ T[:3, 3], Rotation.from_matrix(B).as_quat()]


def rays(u, K):
    return np.column_stack(((u[:, :2] - K[:2, 2]) / K.diagonal()[:2], np.ones(len(u))))


def word_ids(d):
    # Fixed disjoint 16-bit binary words, no training or query-dependent vocabulary.
    d = d.view("<u2").reshape(len(d), 16)
    return (d.astype(np.int32) + np.arange(16, dtype=np.int32) * 65536).ravel()


def histogram(des):
    m = np.cumsum([0] + [len(a) * 16 for a in des])
    w = word_ids(np.vstack(des))
    h = csr_matrix((np.ones(len(w), np.float32), w, m), shape=(len(des), 16 * 65536))
    h.sum_duplicates()
    h.data[:] = 1.0
    return h


def pose_estimate(x, u, K):
    if len(x) < 8 or not np.isfinite(x).all() or not np.isfinite(u).all():
        return None
    good, r, t, ids = cv2.solvePnPRansac(
        x,
        u,
        K,
        None,
        iterationsCount=250,
        reprojectionError=3.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not good or ids is None or len(ids) < 7:
        return None
    keep = ids.ravel()
    for _ in range(2):
        r, t = cv2.solvePnPRefineLM(x[keep], u[keep], K, None, r, t)
        R = cv2.Rodrigues(r)[0].T
        Y = np.einsum("ni,ij->nj", x, R) + t.ravel()
        error = np.linalg.norm(
            Y[:, :2] / np.maximum(1e-8, Y[:, 2:]) * K.diagonal()[:2] + K[:2, 2] - u,
            axis=1,
        )
        keep = np.flatnonzero((error < 3) & (Y[:, 2] > 0.2))
        if len(keep) < 7:
            return None
    if not np.isfinite(R).all() or not np.isfinite(t).all():
        return None
    return R, -R @ t.ravel(), keep, error[keep]
