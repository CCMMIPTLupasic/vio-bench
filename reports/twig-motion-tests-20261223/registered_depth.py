"""Metric, camera-aligned Z input; never fills missing pixels or uses GT."""

from pathlib import Path

import cv2
import numpy as np


def decode_depth(message):
    """Decode ROS Image including padding/endianness; return optical Z in metres."""
    spec = {"16UC1": ("u2", 0.001), "mono16": ("u2", 0.001), "32FC1": ("f4", 1.0)}
    if message.encoding not in spec:
        raise ValueError(f"Unsupported metric depth encoding: {message.encoding}")
    kind, scale = spec[message.encoding]
    dtype = np.dtype((">" if message.is_bigendian else "<") + kind)
    if message.step < message.width * dtype.itemsize or message.step % dtype.itemsize:
        raise ValueError("Invalid depth row stride")
    values = np.frombuffer(message.data, dtype=dtype)
    if values.size != message.height * message.step // dtype.itemsize:
        raise ValueError("Depth payload length mismatch")
    depth = (
        values.reshape(message.height, -1)[:, : message.width].astype(np.float32)
        * scale
    )
    depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
    return depth


def inverse_depth_prior(
    depth,
    *,
    z_min,
    z_max,
    sigma_abs_m,
    sigma_rel,
    edge_relative=0.1,
    max_precision=None,
    noise_model="linear",
    sigma_disp_px=0.5,
    stereo_fb=None,
):
    """Return inverse Z and precision, preserving invalid/mixed-depth pixels.

    sigma_Z = sigma_abs_m + sigma_rel * Z is an explicit assumed noise model,
    not sensor-calibrated confidence. Local 3x3 support only rejects priors.
    """
    if not np.isfinite(
        [z_min, z_max, sigma_abs_m, sigma_rel, edge_relative]
    ).all() or not (
        0 < z_min < z_max and sigma_abs_m > 0 and sigma_rel >= 0 and edge_relative > 0
    ):
        raise ValueError("Invalid metric-depth limits/noise model")
    if noise_model not in ("linear", "disparity"):
        raise ValueError("Unknown depth noise model")
    if noise_model == "disparity" and (
        stereo_fb is None
        or not np.isfinite([stereo_fb, sigma_disp_px]).all()
        or stereo_fb <= 0
        or sigma_disp_px <= 0
    ):
        raise ValueError(
            "Disparity noise requires positive finite fB and sigma_disp_px"
        )
    cap = np.finfo(np.float32).max if max_precision is None else max_precision
    if not np.isfinite(cap) or not 0 < cap <= np.finfo(np.float32).max:
        raise ValueError(
            "Inverse-depth precision cap must be positive and float32-representable"
        )
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError("Depth must be HxW aligned optical Z")
    valid = np.isfinite(depth) & (depth > z_min) & (depth < z_max)
    kernel = np.ones((3, 3), np.uint8)
    lower = cv2.erode(np.where(valid, depth, np.inf), kernel)
    upper = cv2.dilate(np.where(valid, depth, -np.inf), kernel)
    support = cv2.boxFilter(
        valid.astype(np.float32),
        -1,
        (3, 3),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    # OpenCV can replace infinities with float32 extrema in empty windows.
    # Subtract in float64 so a fully missing patch never emits overflow.
    spread = upper.astype(np.float64) - lower.astype(np.float64)
    valid &= (support >= 5) & (spread <= edge_relative * lower.astype(np.float64))
    rho = np.zeros_like(depth)
    precision = np.zeros_like(depth)
    rho[valid] = 1.0 / depth[valid]
    z = depth[valid].astype(np.float64)
    with np.errstate(over="ignore", divide="ignore", under="ignore"):
        # rho=d/(fB): constant disparity uncertainty gives constant inverse-Z
        # precision. Do not use a sensor RGB-D linear sigma_Z for stereo maps.
        sigma_rho = (
            sigma_disp_px / stereo_fb
            if noise_model == "disparity"
            else (sigma_abs_m + sigma_rel * z) / z**2
        )
        precision[valid] = np.minimum(1.0 / sigma_rho**2, cap)
    return rho, precision


def load_prior(asl, image_name, shape, **config):
    path = Path(asl) / "mav0/depth0/data" / (Path(image_name).stem + ".npz")
    with np.load(path, allow_pickle=False) as item:
        depth = item["depth_m"]
    if depth.shape != shape:
        raise ValueError(f"RGB/depth shape mismatch: {shape} vs {depth.shape}")
    return inverse_depth_prior(depth, **config)
