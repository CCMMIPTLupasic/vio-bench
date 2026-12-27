"""Experimental stereo calibration for the KLT scale stage of TWIG Observer.

The two parameters are residuals *after* the depth provider's calibration.
Nuisance motion in the calibration fit is discarded. Only the previous fit
can affect the current pose. No calibration state is shared between streams.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from . import joint_packet as jp


def _linearize(p, rows, K, T, gain, fb, start):
    """Rotation, gyro bias, two free 3D steps, disparity intercept and slope."""
    r, J, _, edge = jp._vision(p, rows, K, T, gain)
    cam = Rotation.from_quat(p[:, 4:]).as_matrix() @ T[:3, :3]
    i, j = rows[:, :2].astype(int).T
    D = (cam[j, :, :2] * np.diag(K)[:2]
         - cam[j, :, 2:] * (rows[:, 4:6] - K[:2, 2])[:, None, :])
    step = D.transpose(0, 2, 1) * rows[:, 6:7, None] * (i-j)[:, None, None]
    H = np.zeros((len(rows), 2, 17))
    H[:, :, :3] = J * (1-2*edge)[:, None, None]
    H[:, :, 3:6] = J * edge[:, None, None]
    H[:, :, 9:12] = step * (1-edge)[:, None, None]
    H[:, :, 12:15] = step * edge[:, None, None]
    # The projection is affine in rho, including the IMU-to-camera lever arm.
    infinite = rows.copy()
    infinite[:, 6] = 0.
    H[:, :, 15] = (jp._vision(p, infinite, K, T, gain)[0] - r) / (rows[:, 6:7] * fb)
    H[:, :, 16] = H[:, :, 15] * (rows[:, 2:3] - K[0, 2]) / K[0, 0]
    return r - (J @ start) * (edge == 0)[:, None], H


def _fit(p, gyro, rows, joint, gain, fb, start, cov):
    K, T, noise = joint.K, joint.T, joint.noise
    r, H = _linearize(p, rows, K, T, gain, fb, start)
    # Gyro and orientation priors follow the standard Observer packet model.
    R = Rotation.from_quat(p[:, 4:])
    innovation = (R[:-1] * (gyro[:-1].inv()*gyro[1:]) * R[1:].inv()).as_rotvec()
    innovation[0] += start
    G = np.zeros((2, 3, 17))
    G[0, :, :3] = np.eye(3)
    G[1, :, :3] = -np.eye(3)
    G[1, :, 3:6] = np.eye(3)
    G[:, :, 6:9] = R[:-1].as_matrix() * np.diff(p[:, 0])[:, None, None]
    G = G.reshape(-1, 17) / noise.gyro
    prior = G.T @ G + np.diag([noise.angle**-2]*6 + [noise.bias**-2]*3 + [0.]*8)
    prior[3:6, 3:6] += np.eye(3) * (noise.end_weight-1) / noise.angle**2
    prior[-2:, -2:] += np.linalg.inv(cov)
    rhs = G.T @ (innovation.ravel() / noise.gyro)

    # Local disparity noise (0.5 px) acts along the displacement derivative.
    u = H[:, :, 15]
    norm = np.linalg.norm(u, axis=1)
    v = u / np.maximum(norm[:, None], 1.e-12)
    shrink = 1. - 1. / np.hypot(1., norm*.5/noise.pixel)
    W = np.eye(2) - shrink[:, None, None] * v[:, :, None] * v[:, None, :]
    H, r = W @ H, (W @ r[:, :, None])[:, :, 0]
    h = H.reshape(-1, 17)
    weights = jp._ray_weights(rows, K, noise.ray_power)
    x = np.zeros(17)
    for _ in range(5):
        e = r + H @ x
        w = min(1., noise.max_tracks/len(rows)) * weights / (noise.pixel**2 + (e*e).sum(1))
        ht = h.T * np.repeat(w, 2)
        normal = prior + np.einsum('ik,kj->ij', ht, h)
        x = np.linalg.solve(normal, rhs - np.einsum('ik,k->i', ht, r.ravel()))
    if np.linalg.cond(normal) > 1.e12:
        return None
    return x[-2:], np.linalg.inv(normal)[-2:, -2:]


class DisparityBias:
    """Optional two-parameter model, evaluated on every accepted triplet."""

    def __init__(self, fb, width, mode):
        if mode not in ('observe', 'apply'):
            raise ValueError('Expected observe or apply')
        if not np.isfinite(fb) or fb <= 0 or not isinstance(width, int) or width <= 0:
            raise ValueError('Expected positive stereo fB and image width')
        self.fb, self.width, self.mode = float(fb), width, mode
        self.theta = np.zeros(2)
        self.cov = np.eye(2) * .5**2
        self.updates = self.applied = self.skipped = 0
        self.samples = self.proposed = 0
        self.sum_px = self.max_abs_px = 0.

    def common(self, K):
        x = (np.array([-.5, self.width-.5]) - K[0, 2]) / K[0, 0]
        endpoints = self.theta[0] + self.theta[1]*x
        return float(np.clip(0., endpoints.min(), endpoints.max()))

    def summary(self, K):
        return dict(mode=self.mode, updates=self.updates, applied=self.applied,
                    skipped=self.skipped, samples=self.samples, proposed=self.proposed,
                    mean_px=self.sum_px / max(self.samples, 1), max_abs_px=self.max_abs_px,
                    intercept_px=float(self.theta[0]),
                    slope_px=float(self.theta[1]), next_px=self.common(K),
                    covariance=self.cov.tolist())

    def step(self, joint, packet, gyro, rows):
        if rows is None or not len(rows):
            return joint.step(packet, gyro, rows)
        K, T, noise = joint.K, joint.T, joint.noise
        b, slope = self.theta
        calibration = rows.astype(float, copy=True)
        calibration[:, 6] -= (b + slope*(rows[:, 2]-K[0, 2])/K[0, 0]) / self.fb
        if not np.isfinite(calibration).all() or np.any(calibration[:, 6] <= 0.):
            self.skipped += 1
            return joint.step(packet, gyro, rows)
        q = self.common(K)
        self.samples += 1
        self.proposed += int(q != 0.)
        self.sum_px += q
        self.max_abs_px = max(self.max_abs_px, abs(q))
        motion = rows
        if self.mode == 'apply' and q:
            motion = rows.astype(float, copy=True)
            motion[:, 6] -= q / self.fb
            self.applied += 1
        start = joint.start.copy()
        result = joint.step(packet, gyro, motion)
        if joint.covariance is None:
            return result
        p = jp.bridge(packet, gyro) if result[1][0] else packet
        for source in (calibration, motion):
            _, ratios, px, epi = jp.measure(p, source, K, T)
            keep, count = jp._support(ratios, px, epi, noise)
            if count >= noise.min_tracks:
                break
        else:
            self.skipped += 1
            return result
        weights = jp._ray_weights(calibration[keep], K, noise.ray_power)
        gain = jp._weighted_median(ratios[keep], weights)
        try:
            fit = _fit(p, gyro, calibration, joint, gain, self.fb, start, self.cov)
            if fit is not None:
                delta, cov = fit
                if np.isfinite(delta).all() and np.isfinite(cov).all():
                    np.linalg.cholesky(cov)
                    self.theta += delta
                    self.cov = cov
                    self.updates += 1
                    return result
        except np.linalg.LinAlgError:
            # Singular translation geometry cannot supply a calibration update.
            pass
        self.skipped += 1
        return result
