"""ROVER cameras for the far-landmarks experiments: models (radtan pinhole / equidistant), ray maps, projection,
VN-100 -> camera extrinsics. Raw Kalibr-style calibs (ROVER calibration.zip) are copied to landmarks/calib/.

Frames: camera x right, y down, z forward. VN-100 body frame B: x forward, y left, z up (VN100-To-Cam row 3 = [1,0,0],
acc_z = +g at rest). "VN100-To-Cam" is read as p_cam = T p_B (same convention as IMU-To-CamLeft, verified for T265 in
tools/rover/rovercalib.py); flowcache.py re-checks the rotation against optical flow (gyro_check).
"""
import os

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))

# name -> (calib file, intrinsics key, extrinsics key, ZIP folder, native size)
CAMS = {
    "d435": ("calib_d435i.yaml", "Cam_Intrinsics", "VN100-To-Cam", "realsense_D435i/rgb", (640, 480)),
    "picam": ("calib_picam.yaml", "Cam_Intrinsics", "VN100-To-Cam", "pi_cam/rgb", (640, 480)),
    "t265": ("calib_t265.yaml", "CamLeft_Intrinsics", "VN100-To-CamLeft", "realsense_T265/cam_left", (848, 800)),
}


class Camera:
    @classmethod
    def pinhole(cls, name, W, H, fx, fy, cx, cy, scale=1.0, R_cB=None):
        """already rectified pinhole camera (FieldSAFE Multisense left image_rect_color, intrinsics from its P).
        R_cB = None: unknown IMU->camera rotation, estimated from flow vs gyro in flowcache.run."""
        self = cls.__new__(cls)
        self.name, self.model, self.D, self.folder = name, "radtan", np.zeros(4), None
        self.W, self.H = int(round(W * scale)), int(round(H * scale))
        s = scale
        self.K = np.array([[fx * s, 0, (cx + 0.5) * s - 0.5], [0, fy * s, (cy + 0.5) * s - 0.5], [0, 0, 1.0]])
        self.R_cB = R_cB
        self.fwd = None if R_cB is None else R_cB @ np.array([1.0, 0, 0])
        self._rays = None
        return self

    def __init__(self, name, scale=1.0):
        f, ki, ke, self.folder, (w, h) = CAMS[name]
        c = yaml.safe_load(open(os.path.join(HERE, "calib", f)))
        d = c[ki]
        fx, fy, cx, cy = map(float, d["intrinsics"])
        self.name = name
        self.model = d["distortion_model"]          # radtan | equidistant
        self.D = np.array(d["distortion_coeffs"], float)
        self.W, self.H = int(round(w * scale)), int(round(h * scale))
        s = scale
        self.K = np.array([[fx * s, 0, (cx + 0.5) * s - 0.5], [0, fy * s, (cy + 0.5) * s - 0.5], [0, 0, 1.0]])
        T = np.array(c[ke], float)
        self.R_cB = T[:3, :3]                        # p_cam = R_cB p_B
        self.fwd = self.R_cB @ np.array([1.0, 0, 0])  # robot forward axis in camera frame
        self._rays = None

    # ---------------------------------------------------------------- pixels <-> unit rays
    def unproject(self, uv):
        """uv (N,2) pixels -> unit rays (N,3)."""
        uv = np.asarray(uv, np.float64).reshape(-1, 1, 2)
        if self.model == "radtan":
            xy = cv2.undistortPoints(uv, self.K, self.D).reshape(-1, 2)
            r = np.concatenate([xy, np.ones((len(xy), 1))], 1)
        else:  # equidistant (Kannala-Brandt): invert theta_d = theta (1 + k1 t^2 + ... + k4 t^8) by Newton
            p = uv.reshape(-1, 2)
            mx = (p[:, 0] - self.K[0, 2]) / self.K[0, 0]
            my = (p[:, 1] - self.K[1, 2]) / self.K[1, 1]
            td = np.hypot(mx, my)
            th = td.copy()
            k1, k2, k3, k4 = self.D
            for _ in range(20):
                t2 = th * th
                f = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - td
                df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
                th = th - f / df
            s = np.where(td > 1e-12, np.sin(th) / np.maximum(td, 1e-12), 1.0)
            r = np.stack([mx * s, my * s, np.cos(th)], 1)
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    def project(self, r):
        """unit rays (...,3) -> pixels (...,2); NaN behind the camera / outside the model's range."""
        r = np.asarray(r, np.float64)
        x, y, z = r[..., 0], r[..., 1], r[..., 2]
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        if self.model == "radtan":
            ok = z > 0.1
            zz = np.where(ok, z, 1.0)
            a, b = x / zz, y / zz
            k1, k2, p1, p2 = self.D
            r2 = a * a + b * b
            rad = 1 + k1 * r2 + k2 * r2 * r2
            ad = a * rad + 2 * p1 * a * b + p2 * (r2 + 2 * a * a)
            bd = b * rad + p1 * (r2 + 2 * b * b) + 2 * p2 * a * b
        else:
            rr = np.hypot(x, y)
            th = np.arctan2(rr, z)
            ok = th < np.deg2rad(88)
            k1, k2, k3, k4 = self.D
            t2 = th * th
            thd = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
            s = np.where(rr > 1e-12, thd / np.maximum(rr, 1e-12), 1.0)
            ad, bd = x * s, y * s
        u = np.where(ok, fx * ad + cx, np.nan)
        v = np.where(ok, fy * bd + cy, np.nan)
        return np.stack([u, v], -1)

    def rays(self):
        """(H,W,3) unit ray of every pixel center (cached)."""
        if self._rays is None:
            u, v = np.meshgrid(np.arange(self.W), np.arange(self.H))
            self._rays = self.unproject(np.stack([u.ravel(), v.ravel()], 1)).reshape(self.H, self.W, 3).astype(np.float32)
        return self._rays

    def derot_maps(self, R_rel):
        """Maps for cv2.remap so that remap(img_{t+K}) is img_{t+K} rotated back into the orientation of frame t.
        R_rel: rotation taking a world-fixed direction from camera frame t to camera frame t+K (r' = R_rel r)."""
        r = self.rays().reshape(-1, 3) @ R_rel.T.astype(np.float32)
        uv = self.project(r).reshape(self.H, self.W, 2).astype(np.float32)
        return np.nan_to_num(uv[..., 0], nan=-1e4), np.nan_to_num(uv[..., 1], nan=-1e4)


def az_el(r):
    """azimuth (right +) and elevation (up +) of camera-frame rays, degrees."""
    return np.degrees(np.arctan2(r[..., 0], r[..., 2])), np.degrees(np.arctan2(-r[..., 1], np.hypot(r[..., 0], r[..., 2])))
