import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from collections import deque
LK=dict(winSize=(21,21),maxLevel=3,criteria=(3,30,.01))
def match_sparse(left, right, points):
    """Rectified epipolar ZNCC, uniqueness test, subpixel peak interpolation."""
    radius, maxdisp = 5, 96
    ds = np.full(len(points), np.nan)
    for i, (u, v) in enumerate(points.astype(int)):
        lo = max(radius, u - maxdisp)
        if (
            u - lo < 4
            or v < radius
            or v + radius >= left.shape[0]
            or u + radius >= left.shape[1]
        ):
            continue
        tpl = left[v - radius : v + radius + 1, u - radius : u + radius + 1]
        strip = right[v - radius : v + radius + 1, lo - radius : u + radius + 1]
        score = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)[0]
        j = int(score.argmax())
        if j == 0 or j + 1 == len(score) or score[j] < 0.82:
            continue
        runnerup = max(
            score[: max(0, j - 2)].max(initial=-1), score[j + 3 :].max(initial=-1)
        )
        if score[j] - runnerup < 0.06:
            continue
        a, b, c = map(float, score[j - 1 : j + 2])
        frac = (
            np.clip(0.5 * (a - c) / (a - 2 * b + c), -0.5, 0.5)
            if a - 2 * b + c < -1e-6
            else 0.0
        )
        ds[i] = u - (lo + j + frac)
    return ds
def temporal(a, b, bridge=(), selection="global", disparity=None, max_corners=600):
    # Per-tile contrast thresholds keep darker, low-contrast ground regions
    # represented even when there are high-contrast treetops in the image.
    mask = np.zeros_like(a)
    mask[12:-12, 12:-12] = 255
    if selection == "global":
        p = cv2.goodFeaturesToTrack(a, max_corners, 0.009, 7, mask=mask, blockSize=5)
    else:
        if selection == "depth-grid":
            if disparity is None:
                raise ValueError("depth-grid needs a disparity map")
            mask[(disparity < 2.5) | (disparity > 80)] = 0
        pts = []
        tile_budget = max(
            1, max_corners // (((a.shape[0] + 79) // 80) * ((a.shape[1] + 79) // 80))
        )
        for y in range(0, a.shape[0], 80):
            for x in range(0, a.shape[1], 80):
                tile = a[y : y + 80, x : x + 80]
                local = cv2.goodFeaturesToTrack(
                    tile,
                    tile_budget,
                    0.009,
                    7,
                    mask=mask[y : y + 80, x : x + 80],
                    blockSize=5,
                )
                if local is not None:
                    pts.append(local + np.float32([x, y]))
        p = np.concatenate(pts) if pts else None
    if p is None:
        return np.empty((0, 2), "f"), np.empty((0, 2), "f")
    tracked = p.copy()
    prev = a
    for img in (*bridge, b):
        if len(p) == 0:
            break
        q, s, _ = cv2.calcOpticalFlowPyrLK(prev, img, tracked, None, **LK)
        back, r, _ = cv2.calcOpticalFlowPyrLK(img, prev, q, None, **LK)
        ok = (
            (s.ravel() > 0)
            & (r.ravel() > 0)
            & (np.linalg.norm(back[:, 0] - tracked[:, 0], axis=1) < 0.5)
        )
        ok &= ((q[:, 0] > 4) & (q[:, 0] < np.array([a.shape[1], a.shape[0]]) - 5)).all(
            axis=1
        )
        p, tracked = p[ok], q[ok]
        prev = img
    return p[:, 0], tracked[:, 0]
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
def gyro_between(t0, t1, ts, w):
    inner = ts[
        np.searchsorted(ts, t0, side="right") : np.searchsorted(ts, t1, side="left")
    ]
    grid = np.r_[t0, inner, t1]
    if np.max(np.diff(grid)) > 0.025:
        return None
    # Left-hold uses only samples already available at the start of each
    # subinterval, including the final fraction before the camera timestamp.
    ids = np.searchsorted(ts, grid[:-1], side="right") - 1
    if np.any(ids < 0) or np.any(grid[1:] - ts[ids] > 0.025):
        return None
    rate = w[ids]
    body = np.eye(3)
    for Ri in Rotation.from_rotvec(rate * np.diff(grid)[:, None]).as_matrix():
        body = body @ Ri
    return body.T
class DisparityCalibrator:
    """Use only previous moving pairs with measurable four-view curvature."""

    def __init__(self, nominal=1.5):
        self.nominal = float(nominal)
        self.history = deque(maxlen=75)

    def bias(self):
        if len(self.history) < 10:
            return self.nominal
        return self.nominal + float(np.clip(np.median(self.history), -1.0, 1.0))

    def observe(self, stats):
        information, gradient = stats[:2]
        if information >= 4 and stats[5] >= 20 and np.isfinite(gradient):
            self.history.append(-gradient / information)
def refine(p, q, source, target, K, fb, R, initial, stats=None, bias=1.5):
    if initial is None or R is None:
        return None, 0
    pre = np.isfinite(source) & (source > 2) & (source < 96) & (source + bias > 1.0)
    p, q, d0, d1 = p[pre], q[pre], source[pre] + bias, target[pre] + bias
    if len(p) < 8:
        return None, 0
    f, c = K[0, 0], K[:2, 2]
    v = np.column_stack(((p - c) / f, np.ones(len(p)))) @ R.T
    t = -R @ initial[:3, 3]
    d = d0.astype(float).copy()

    def predict():
        M = v + (d / fb)[:, None] * t
        z = M[:, 2].clip(0.1)
        n = M[:, :2] / z[:, None]
        return z, n, n * f + c, d / z

    z, n, uv, disp = predict()
    # Reject ambiguous temporal correspondences and independently gate the right
    # observation at the second time. A lost stereo match leaves its temporal track usable.
    good = (np.linalg.norm(uv - q, axis=1) < 4) & (z > 0.12)
    if good.sum() < 8:
        return None, 0
    right_ok = (
        np.isfinite(d1) & (d1 > 2 + bias) & (d1 < 96 + bias) & (np.abs(d1 - disp) < 3)
    )
    d1 = np.nan_to_num(d1)
    for _ in range(6):
        z, n, uv, disp = predict()
        res = np.column_stack((uv - q, d - d0, disp - d1))
        weight = np.ones_like(res)
        weight[:, :2] = (
            np.minimum(1, 1 / np.linalg.norm(res[:, :2], axis=1).clip(0.01)) / 0.7**2
        )[:, None]
        weight[:, 2:] = np.minimum(1, 0.8 / np.abs(res[:, 2:]).clip(0.01)) / 0.6**2
        weight[:, 3] *= right_ok
        weight *= good[:, None]
        jt = np.zeros((len(d), 4, 3))
        scale = f * d / (fb * z)
        jt[:, 0, 0] = scale
        jt[:, 1, 1] = scale
        jt[:, :2, 2] = -scale[:, None] * n
        jt[:, 3, 2] = -d * d / (fb * z * z)
        jd = np.column_stack(
            (
                (t[:2] - n * t[2]) * f / (fb * z[:, None]),
                np.ones(len(d)),
                v[:, 2] / z**2,
            )
        )
        htd = np.einsum("nki,nk,nk->ni", jt, weight, jd)
        hdd = np.einsum("nk,nk,nk->n", jd, weight, jd).clip(1e-9)
        hd = np.einsum("nk,nk,nk->n", jd, weight, res)
        H = np.einsum("nki,nk,nkj->ij", jt, weight, jt) - htd.T @ (htd / hdd[:, None])
        g = np.einsum("nki,nk,nk->i", jt, weight, res) - htd.T @ (hd / hdd)
        dt = np.linalg.lstsq(H + 1e-7 * np.eye(3), -g, rcond=None)[0]
        delta = -(hd + htd @ dt) / hdd
        t += dt
        d = np.maximum(1.0, d + delta)
        if np.linalg.norm(dt) < 1e-5 and np.max(np.abs(delta)) < 0.002:
            break
    if stats is not None:
        # Profile the additive stereo disparity offset after eliminating each
        # landmark disparity and the three translation coordinates. This is a
        # local linearization around the existing +1.5 px calibration.
        jb = np.zeros_like(res)
        jb[:, 2:] = -1
        hdb = np.sum(jd * weight * jb, axis=1)
        htb = np.einsum("nki,nk,nk->i", jt, weight, jb) - htd.T @ (hdb / hdd)
        hbb = np.sum(jb * weight * jb) - np.sum(hdb * hdb / hdd)
        gb = np.sum(jb * weight * res) - np.sum(hdb * hd / hdd)
        x = np.linalg.lstsq(H, htb, rcond=None)[0]
        information = hbb - htb @ x
        gradient = gb - g @ x
        # Return derivative of the camera displacement in the initial frame.
        stats[:] = [
            information,
            gradient,
            *(R.T @ x),
            int(np.count_nonzero(good & right_ok)),
        ]
    T = np.eye(4)
    T[:3, :3] = R.T
    T[:3, 3] = -R.T @ t
    return T, int(good.sum())
