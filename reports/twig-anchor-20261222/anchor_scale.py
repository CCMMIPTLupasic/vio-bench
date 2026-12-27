"""Experimental stereo-only scale calibration. Replaces JointStepper.step at the call site.

Call calibrator.step(joint_stepper, poses, gyro, raw_tracks) once per packet.
Construct a new calibrator for each stream. Preserve the raw turn check upstream.
"""
import numpy as np
from rig import joint_packet as jp
from latent import solve


class AnchorScale:
    def __init__(self, focal_baseline, image_width=640):
        self.fb = float(focal_baseline)
        self.width = image_width
        if not (np.isfinite(self.fb) and self.fb > 0 and self.width > 0):
            raise ValueError('Positive fB and image width required')
        self.theta = np.zeros(2)            # disparity intercept, slope in normalized x
        self.cov = np.eye(2) * 0.5**2       # assumed prior, in square pixels

    def common(self, K):
        # Pixel coordinates range from -0.5 to W-0.5 at the physical sensor edges.
        x = (np.array([-0.5, self.width-0.5]) - K[0, 2]) / K[0, 0]
        endpoints = self.theta[0] + self.theta[1]*x
        return float(np.clip(0., endpoints.min(), endpoints.max()))

    def step(self, joint, packet, gyro, rows):
        if rows is None or not len(rows):
            return joint.step(packet, gyro, rows)
        K, T, noise = joint.K, joint.T, joint.noise
        if joint.normal is None or noise.ray_power != 1.:
            raise ValueError('Use the KLT covariance-enabled stream with ray_power=1')
        if not np.isclose(K[0, 2], (self.width-1)/2):
            raise ValueError('Only validated with a centered stereo principal point')
        if noise.depth_rel or noise.camera_y_angle is not None:
            raise ValueError('Unsupported depth or angular noise model')
        calibration = rows.astype(float, copy=True)
        b, slope = self.theta
        calibration[:, 6] -= b / self.fb
        horizontal = slope*(calibration[:, 2]-K[0, 2])/K[0, 0]/self.fb
        calibration[:, 6] -= horizontal
        motion = calibration.copy()
        motion[:, 6] += (b-self.common(K))/self.fb
        motion[:, 6] += horizontal
        if np.any(calibration[:, 6] <= 0.) or np.any(motion[:, 6] <= 0.):
            raise ValueError('Calibration outside the domain of positive disparity')
        start = joint.start.copy()
        output, info = joint.step(packet, gyro, motion)
        if joint.covariance is None:
            return output, info
        # The next packet will consume this estimate. Keep the two fits separate.
        p = jp.bridge(packet, gyro) if info[0] else packet
        _, ratios, px, epi = jp.measure(p, calibration, K, T)
        keep, count = jp._support(ratios, px, epi, noise)
        if count < noise.min_tracks:
            _, ratios, px, epi = jp.measure(p, motion, K, T)
            keep, count = jp._support(ratios, px, epi, noise)
        assert count >= noise.min_tracks
        w = jp._ray_weights(calibration[keep], K, noise.ray_power)
        gain = jp._weighted_median(ratios[keep], w)
        weights = jp._ray_weights(calibration, K, noise.ray_power)
        delta, self.cov = solve(p, gyro, calibration, K, T, gain, start, noise, weights,
                                variance=self.cov, fb=self.fb, sigma=.5)
        self.theta += delta
        return output, info
