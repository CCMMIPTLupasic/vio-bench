import numpy as np, cv2
from rays_rosario import RectifiedRays


class Stereo:
    def __init__(self, K, spec, shape):
        opts = spec["sgbm"].copy()
        n = opts.pop("ndisp")
        self.min = opts.pop("min_valid_disparity")
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=n,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
            **opts,
        )
        self.fb = spec["fb"]
        self.rays = RectifiedRays(
            dict(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2]), shape
        )

    def compute(self, left, right, legacy=False):
        disp = self.matcher.compute(left, right).astype("f") / 16.0
        depth = self.fb / np.maximum(disp, 0.1)
        zmax = 20.73201589241105
        ok = (disp > self.min) & (depth > 0.3) & (depth < zmax)
        kernel = np.ones((3, 3), "B")
        lo = cv2.erode(np.where(ok, depth, np.inf), kernel)
        hi = cv2.dilate(np.where(ok, depth, -np.inf), kernel)
        count = cv2.boxFilter(
            ok.astype("f"), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
        )
        ok &= (count >= 5) & (hi.astype("d") - lo <= 0.1 * lo.astype("d"))
        u = np.zeros_like(depth)
        u[ok] = 1.0 / depth[ok]
        if not legacy:
            rho, jac, front = self.rays.triangulate(u[ok].astype("d"), self.fb, ok)
            u[ok] = np.where(
                front & (jac > 0) & (rho > 1 / zmax) & (rho < 1 / 0.3), rho, 0
            )
        return u
