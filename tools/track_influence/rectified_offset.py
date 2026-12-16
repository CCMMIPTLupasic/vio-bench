"""Experimental stereo-disparity correction for a specified rectified camera pair."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RectifiedOffset:
    """Supply the calibration explicitly, independent of the frame-list digest."""

    shape: tuple
    # Pixel-space model after undistortion and rectification
    intrinsics: tuple
    fb: float
    offset_px: float

    def __post_init__(self):
        if len(self.shape) != 2 or any(
            not isinstance(x, int) or x <= 0 for x in self.shape
        ):
            raise ValueError("Invalid image dimensions")
        if (
            len(self.intrinsics) != 4
            or min(self.intrinsics[:2]) <= 0
            or self.fb <= 0
            or not all(
                math.isfinite(x) for x in (*self.intrinsics, self.fb, self.offset_px)
            )
        ):
            raise ValueError("Invalid rectified stereo calibration")

    def apply(self, rho, precision, *, intrinsics, noise, already_corrected=False):
        """Correct accepted optical inverse depths only. Keep input arrays unchanged.

        Call after stereo range masks. The disparity offset is a fixed calibration
        parameter, so d(rho_corrected)/d(rho)=1. No precision rescaling is needed.
        """
        if already_corrected:
            raise ValueError("Depth already corrected")
        if rho.shape != self.shape or precision.shape != self.shape:
            raise ValueError("Unexpected stereo dimensions")
        if rho.dtype.kind != "f" or precision.dtype.kind != "f":
            raise TypeError("Expected floating-point arrays")
        if noise.get("noise_model") != "disparity":
            raise ValueError("Only rectified stereo with disparity noise is supported")
        coords = tuple(intrinsics[k] for k in ("fx", "fy", "cx", "cy"))
        if not np.allclose(
            [*coords, noise["stereo_fb"]],
            [*self.intrinsics, self.fb],
            atol=1.0e-6,
            rtol=1.0e-7,
        ):
            raise ValueError("Different rectified camera model")
        near, far = noise["z_min"], noise["z_max"]
        if not (0 < near < far < math.inf):
            raise ValueError("Invalid depth range")
        q = (precision > 0) & np.isfinite(precision) & np.isfinite(rho) & (rho > 0)
        fixed = rho[q].astype(np.float64) + self.offset_px / self.fb
        valid = (fixed > 1 / far) & (fixed < 1 / near)
        result = np.zeros_like(rho)
        weights = np.zeros_like(precision)
        result[q] = np.where(valid, fixed, 0.0)
        weights[q] = np.where(valid, precision[q], 0.0)
        return result, weights


# Specific to the observed M3ED OVC rig and rectification used by the experiment.
# Caller must check rig identity. Never infer the rig from image dimensions.
M3ED_OVC = RectifiedOffset(
    (400, 640),
    (528.7270596151636, 528.7270596151636, 319.5, 199.5),
    63.45581447888104,
    1.5,
)
