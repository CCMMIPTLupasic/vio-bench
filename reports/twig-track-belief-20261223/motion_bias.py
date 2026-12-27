import numpy as np
from scipy.spatial.transform import Rotation


def integrate(t, stamps, omega, *, interpolation="hold", bias_times=(), biases=()):
    """Integrate body rates with cuts at pose times.

    Linear mode interpolates raw rates, waiting for the bracketing gyro sample.
    Bias estimates are piecewise constant and never affect preceding intervals.
    """
    if interpolation not in ("hold", "linear"):
        raise ValueError("Expected hold or linear integration")
    if len(bias_times) != len(biases):
        raise ValueError("Expected one bias per timestamp")
    if len(bias_times):
        bias_times = np.asarray(bias_times)
        if (
            np.any(np.diff(bias_times) <= 0)
            or not np.isfinite(bias_times).all()
            or np.shape(biases) != (len(bias_times), 3)
            or not np.isfinite(biases).all()
        ):
            raise ValueError("Invalid bias timeline")
        if interpolation == "hold":
            idx = bias_times.searchsorted(stamps, side="right") - 1
            omega = omega.copy()
            omega[idx >= 0] -= np.asarray(biases)[idx[idx >= 0]]
    cuts = np.unique(np.r_[stamps[(stamps > t[0]) & (stamps < t[-1])], t])
    if interpolation == "linear" and len(bias_times):
        cuts = np.union1d(cuts, bias_times[(bias_times > t[0]) & (bias_times < t[-1])])
    ii = stamps.searchsorted(cuts[:-1], side="right") - 1
    if min(ii) < 0 or max(cuts[1:] - stamps[ii]) > 0.05:
        raise ValueError("Missing or stale IMU sample")
    rate = omega[ii]
    dt = np.diff(cuts)
    if interpolation == "linear":
        if t[-1] > stamps[-1]:
            raise ValueError("Missing right IMU sample")
        span = stamps[ii + 1] - stamps[ii]
        if np.any((span <= 0) | (span > 0.05)):
            raise ValueError("Invalid IMU sample bracket")
        fraction = (cuts[:-1] - stamps[ii] + 0.5 * dt) / span
        rate += fraction[:, None] * (omega[ii + 1] - omega[ii])
        if len(bias_times):
            idx = bias_times.searchsorted(cuts[:-1], side="right") - 1
            rate[idx >= 0] -= np.asarray(biases)[idx[idx >= 0]]
    steps = Rotation.from_rotvec(rate * dt[:, None])
    result = np.empty((len(cuts), 3, 3))
    result[0] = np.eye(3)
    for k, mat in enumerate(steps.as_matrix()):
        result[k + 1] = result[k] @ mat
    return Rotation.from_matrix(result[cuts.searchsorted(t)])
