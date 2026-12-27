"""Optional fixed inverse-depth calibration derived from an IMU-only scale fit.

This is a separate experimental control, not an automatic property of the IMU
factor. Calibrated depth = s * stereo depth, rho = rho_stereo / s. Propagate
conditional stereo noise under this deterministic transform; uncertainty of s
itself is not modeled by this control. Extrinsic translations stay metric.
"""
import math


def calibrated_depth_prior(raw_inverse_depth,raw_weight,scale):
    scale=float(scale)
    if not math.isfinite(scale) or not .5<=scale<=2.:
        raise ValueError('Experimental stereo depth scale must be finite in [.5,2]')
    return raw_inverse_depth/scale,raw_weight*scale**2
