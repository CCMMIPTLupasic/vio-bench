"""Calibrated priors for the two verified, raw SGBM inputs to online VIO."""

import numpy as np

from rgbd_inputs import RGBDSequence


# The manifest binds the rectification, image index, SGBM parameters and map bytes.
M3ED = '5c344170005debc0f02abf895a8906c3ac4aabff2a4d0a05b8312575e6faee1d'
ROSARIO = '183b1c6bb98bd822ad21286b09d6d5aa9b1c7ba8b2f5923924ebded8cc86e883'
MODELS = {M3ED: 'm3ed_tree_tunnel_disparity_plus_1.5px_v1',
          ROSARIO: 'rosario_sequence03_rectified_rays_v1'}

# ClearML d0baa164ab0445af8bdb341180839e57, setup.json / ray_calibration.
# Published cam1.T_cn_cnm1 expressed in the prepared left/right pixel frames.
ROSARIO_RIGHT_FROM_LEFT = np.array([
    [0.9999885942035768, 0.00014195077777690395, -0.004745982041071538, -0.11870052618239987],
    [-0.00014907493787758632, 0.9999988711100551, -0.0015931192160953908, -0.0001453660146559346],
    [0.00474615683296427, 0.0015938507440377715, 0.9999871839304844, -0.0020691324350665414],
])


class RectifiedRays:
    """Project (u-d, v) onto the calibrated epipolar line, holding the left ray fixed."""

    def __init__(self, intrinsics, shape):
        fx, fy, cx, cy = (intrinsics[k] for k in ('fx', 'fy', 'cx', 'cy'))
        v, u = np.indices(shape, dtype=np.float64)
        ray = np.stack(((u - cx) / fx, (v - cy) / fy, np.ones(shape)), axis=-1)
        rotation = ROSARIO_RIGHT_FROM_LEFT[:, :3]
        tx, ty, self.tz = ROSARIO_RIGHT_FROM_LEFT[:, 3]
        ax, ay, self.az = np.moveaxis(ray @ rotation.T, -1, 0)
        x, y = ax / self.az, ay / self.az
        ju, jv = fx * (tx - x * self.tz), fy * (ty - y * self.tz)
        norm2 = ju**2 + jv**2
        # Right pixel = pixel at infinity + lambda * (ju, jv),
        # where lambda = rho / (az + rho * tz).
        self.intercept = (ju * (u - (fx*x + cx)) + jv * (v - (fy*y + cy))) / norm2
        self.slope = -ju / norm2

    def triangulate(self, raw_rho, fb, pixels):
        disparity = raw_rho * fb
        lam = self.intercept[pixels] + self.slope[pixels] * disparity
        denom = 1 - self.tz * lam
        with np.errstate(divide='ignore', invalid='ignore'):
            rho = self.az[pixels] * lam / denom
            jac = self.az[pixels] * self.slope[pixels] / denom**2
            right_z_times_rho = self.az[pixels] / denom
        return rho, jac, right_z_times_rho > 0


class OnlineDepthSequence(RGBDSequence):
    """Keep native range, edge and support gates before correcting accepted priors."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.geometry = self.identity['manifest_sha256']
        if self.geometry not in MODELS:
            return
        if self.noise.get('noise_model') != 'disparity':
            raise ValueError('Calibrated stereo priors require disparity noise; use raw mode for linear noise')
        self.identity['depth_geometry'] = MODELS[self.geometry]
        if self.geometry == ROSARIO:
            self.rays = RectifiedRays(self.intrinsics, self.shape)

    def load(self, timestamp_ns, image):
        rho, precision = super().load(timestamp_ns, image)
        if self.geometry not in MODELS:
            return rho, precision
        pixels = precision > 0
        raw = rho[pixels].astype(np.float64)
        fb = self.noise['stereo_fb']
        if self.geometry == M3ED:
            corrected = raw + 1.5 / fb
            weights = precision[pixels]
        else:
            corrected, jac, in_front = self.rays.triangulate(raw, fb, pixels)
            valid_jac = in_front & np.isfinite(jac) & (jac > 0)
            weights = np.zeros_like(raw)
            weights[valid_jac] = np.minimum(self.max_precision,
                1 / (self.noise['sigma_disp_px'] * jac[valid_jac])**2)
        valid = ((corrected > 1 / self.noise['z_max']) &
                 (corrected < 1 / self.noise['z_min']) & (weights > 0))
        rho[pixels] = np.where(valid, corrected, 0)
        precision[pixels] = np.where(valid, weights, 0)
        return rho, precision
