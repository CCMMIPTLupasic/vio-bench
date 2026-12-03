"""Two-frame binocular reprojection with gyro rotation, free translation and landmark disparities."""

from collections import deque
import numpy as np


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
