"""Experimental, centered rectified stereo KLT. One instance per stream.

Replace joint.step(p, gyro, points) with calibration.step(joint, p, gyro, points).
Camera calibration, rotation conventions and stepper are those in fusion/factors/rig.
"""
import numpy as np
from rig import joint_packet as jp
from free_motion import fit


class StereoScale:
    def __init__(self, focal_baseline, width=640, min_per_quadrant=10):
        self.fb = float(focal_baseline)
        if not (np.isfinite(self.fb) and self.fb > 0 and width > 0 and min_per_quadrant > 0):
            raise ValueError('Invalid stereo parameters')
        self.width = width
        self.minimum = min_per_quadrant
        self.theta = np.zeros(2)
        self.cov = np.eye(2) * 0.25
        self.updates = 0

    def common(self, K):
        # Linearized estimate at the edge with smaller disparity residual.
        x = 0.5 * self.width / K[0, 0]
        h = np.array([1., -np.copysign(x, self.theta[1])])
        lower = h @ self.theta
        sd = np.sqrt(h @ self.cov @ h)
        if lower < -1.96 * sd:
            return lower
        endpoints = self.theta[0] + np.array([-x, x]) * self.theta[1]
        return float(np.clip(0., endpoints.min(), endpoints.max()))

    def step(self, joint, packet, gyro, rows):
        if rows is None or not len(rows):
            return joint.step(packet, gyro, rows)
        K, T, noise = joint.K, joint.T, joint.noise
        if joint.normal is None or noise.ray_power != 1. or noise.depth_rel or noise.camera_y_angle is not None:
            raise ValueError('Expected covariance-enabled KLT profile')
        if not np.isclose(K[0, 2], (self.width - 1) / 2):
            raise ValueError('Requires a centered x principal point')
        motion = rows.astype(float, copy=True)
        motion[:, 6] -= self.common(K) / self.fb
        if np.any(motion[:, 6] <= 0):
            raise ValueError('Correction outside positive inverse depth domain')
        start = joint.start.copy()
        result = joint.step(packet, gyro, motion)
        if joint.covariance is None:
            return result
        # The spatial check never removes observations from the pose estimator.
        q = (rows[:, 2] > K[0, 2]).astype(int) + 2 * (rows[:, 3] > K[1, 2])
        if np.bincount(q, minlength=4).min() < self.minimum:
            return result
        p = jp.bridge(packet, gyro) if result[1][0] else packet
        b, s = self.theta
        calibration = rows.astype(float, copy=True)
        calibration[:, 6] -= b / self.fb
        calibration[:, 6] -= s * (rows[:, 2] - K[0, 2]) / K[0, 0] / self.fb
        if np.any(calibration[:, 6] <= 0):
            return result
        for source in (calibration, motion):
            _, ratios, px, epi = jp.measure(p, source, K, T)
            keep, count = jp._support(ratios, px, epi, noise)
            if count >= noise.min_tracks:
                break
        else:
            return result
        weights = jp._ray_weights(calibration[keep], K, noise.ray_power)
        gain = jp._weighted_median(ratios[keep], weights)
        weights = jp._ray_weights(calibration, K, noise.ray_power)
        delta, cov = fit(p, gyro, calibration, K, T, gain, start, noise, weights,
                         self.cov, self.fb, 'free')
        if not np.isfinite(delta).all() or not np.isfinite(cov).all() or np.linalg.eigvalsh(cov).min() <= 0:
            return result
        self.updates += int(not np.array_equal(cov, self.cov))
        self.theta += delta
        self.cov = cov
        return result
