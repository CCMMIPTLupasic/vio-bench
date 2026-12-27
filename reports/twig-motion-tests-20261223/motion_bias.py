"""Experimental motion-only gyro calibration on rectified monocular image pairs.

The input trajectory is body-to-world, in TUM xyzw format. The graph supplies
motion gating, an initial displacement and the reference for local steps.
No stationary windows or absolute heading measurements are used for fitting.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def rotation_correction(pred, target, displacement, focal):
    """Fit a left rotation correction and two nuisance translation angles.

    pred is the first camera's bearing after raw gyro rotation to the second
    camera. target and displacement are expressed in that second camera.
    """
    distance = np.linalg.norm(displacement)
    if len(pred) < 32 or distance < 1e-8:
        return None
    initial = displacement / distance
    direction = initial.copy()
    rotation = np.eye(3)
    for iteration in range(9):
        x = pred @ rotation.T
        tangent = np.linalg.svd(direction[None, :])[2][1:].T
        normal = np.cross(direction, target)
        length = np.maximum(0.12, np.linalg.norm(normal, axis=1))
        normal /= length[:, None]
        jac = np.column_stack(
            [np.cross(x, normal), np.cross(target, x) @ tangent / length[:, None]]
        )
        rhs = -np.sum(x * normal, axis=1)
        w = 1 / (1 + (rhs * focal / (2 if iteration < 3 else 0.8)) ** 2)
        H = np.einsum("ni,n,nj->ij", jac, w, jac)
        delta = np.linalg.solve(H + np.diag([1e-5] * 3 + [1e-7] * 2), jac.T @ (w * rhs))
        rotation = Rotation.from_rotvec(delta[:3]).as_matrix() @ rotation
        direction += tangent @ delta[3:]
        direction /= np.linalg.norm(direction)
        if np.linalg.norm(delta) < 1e-6:
            break
    correction = Rotation.from_matrix(rotation).as_rotvec()
    info = H[:3, :3] - H[:3, 3:] @ np.linalg.solve(
        H[3:, 3:] + 1e-10 * np.eye(2), H[3:, :3]
    )
    if (
        np.linalg.cond(info) < 300
        and np.linalg.norm(correction) < 0.08
        and np.linalg.norm(direction - initial) < 0.65
    ):
        return correction
    return None


def image_correction(a, b, K, gyro_camera, displacement):
    """Find fresh forward/backward tracks. No depth or external confidence."""
    import cv2

    height, width = a.shape
    corners = cv2.goodFeaturesToTrack(a, 600, 0.008, 12, blockSize=7)
    if corners is None:
        return None
    u = corners[:, 0].astype(float)
    f, c = np.diag(K)[:2], K[:2, 2]
    rays = np.column_stack(((u - c) / f, np.ones(len(u))))
    pred = rays @ gyro_camera.T
    if np.any(pred[:, 2] <= 0):
        return None
    seed = pred[:, :2] / pred[:, 2, None] * f + c
    opts = dict(
        winSize=(21, 21),
        maxLevel=3,
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    points = np.ascontiguousarray(seed, dtype=np.float32).reshape(-1, 1, 2)
    v, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, corners, points, **opts)
    if v is None:
        return None
    back, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, v, corners.copy(), **opts)
    if back is None:
        return None
    v = v[:, 0].astype(float)
    mask = ok[:, 0].astype(bool) & valid[:, 0].astype(bool)
    mask &= np.linalg.norm(back[:, 0] - u, axis=1) < 0.6
    for xy in (u, v):
        mask &= (xy > 15).all(1) & (xy < [width - 15, height - 15]).all(1)
    target = np.column_stack(((v[mask] - c) / f, np.ones(mask.sum())))
    return rotation_correction(pred[mask], target, displacement, np.mean(f))


def fit_bias(rates, errors, slope_sd=0.01):
    """Soft L1 fit of a 3D intercept with turn-dependent nuisance slopes.

    Reduce prior slope variance when only one sign of rotation is observed.
    This is an experimental regularizer, not a sensor noise specification.
    """
    u, y = np.asarray(rates), np.asarray(errors)
    if (
        len(u) < 10
        or u.ndim != 1
        or y.shape != (len(u), 3)
        or slope_sd <= 0
        or not np.isfinite(u).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError(
            "Need at least ten finite rate and 3D residual pairs and a positive slope prior"
        )
    energy = np.array([np.sum(u[u < 0] ** 2), np.sum(u[u > 0] ** 2)])
    balance = 4 * np.prod(energy) / max(energy.sum() ** 2, 1.0e-20)
    X = np.column_stack([np.ones(len(u)), u])
    intercept = []
    for yi in y.T:
        center = np.median(yi)
        scale = max(0.0005, 1.4826 * np.median(abs(yi - center)))
        prior = np.diag([0, (scale / slope_sd) ** 2 / max(balance, 1.0e-8)])
        z = np.array([center, 0.0])
        for _ in range(30):
            w = 1 / np.sqrt(1 + ((yi - np.einsum("ij,j->i", X, z)) / scale) ** 2)
            step = np.linalg.solve(
                np.einsum("ni,nj->ij", X, w[:, None] * X) + prior,
                np.einsum("ni,n->i", X, w * yi),
            )
            if np.linalg.norm(step - z) < 1.0e-10:
                break
            z = step
        intercept.append(z[0])
    return np.array(intercept)


class MotionBias:
    """One completed block at a time. Store residuals, never the source images."""

    def __init__(self, body_from_camera, K, warmup=20, update=10):
        if warmup < 1 or update < 1:
            raise ValueError("Positive block counts required")
        self.T, self.K = body_from_camera, K
        self.warmup, self.update = warmup, update
        self.rates, self.errors = [], []
        self.count = 0

    def observe(self, poses, raw_rotation, image):
        if (
            len(poses) < 3
            or len(poses) % 2 == 0
            or len(raw_rotation) != len(poses)
            or not np.all(np.diff(poses[:, 0]) > 0)
        ):
            raise ValueError("Expected complete consecutive two-step increments")
        t, p = poses[:, 0], poses[:, 1:4]
        r = Rotation.from_quat(poses[:, 4:8])
        C, arm = self.T[:3, :3], self.T[:3, 3]
        K = self.K
        centers = p + r.apply(arm)
        start, end = 0, len(t) - 1
        dt = t[end] - t[start]
        if dt >= 1.6 or np.linalg.norm(p[end] - p[start]) / dt <= 0.15:
            return None
        rate = (r[start].inv() * r[end]).as_rotvec() @ (-C[:, 1]) / dt
        self.count += 1
        for i in range(start, end, 2):
            j = i + 2
            duration = t[j] - t[i]
            if np.linalg.norm(p[j] - p[i]) / duration <= 0.15:
                continue
            xyz = (r[j].as_matrix() @ C).T @ (centers[j] - centers[i])
            gyro = C.T @ (raw_rotation[j].inv() * raw_rotation[i]).as_matrix() @ C
            correction = image_correction(image(i), image(j), K, gyro, xyz)
            if correction is not None:
                self.rates.append(rate)
                self.errors.append(C @ correction / duration)
        if (
            self.count >= self.warmup
            and (self.count - self.warmup) % self.update == 0
            and len(self.errors) >= 10
        ):
            return fit_bias(self.rates, self.errors)
        return None


def calibrate(poses, raw_rotation, body_from_camera, K, image, warmup=20, update=10):
    """Yield (pose index, body bias in rad/s) after each completed update.

    image(i) loads the rectified grayscale frame at poses[i,0]. raw_rotation
    is the uncorrected integrated gyro Rotation evaluated at the same times.
    warmup and update count moving blocks of up to ten camera steps.
    Use the initial camera cadence to keep blocks shorter than 1.6 seconds.
    """
    t = poses[:, 0]
    if not np.all(np.diff(t) > 0):
        raise ValueError("Expected strictly increasing timestamps")
    state = MotionBias(body_from_camera, K, warmup, update)
    if len(t) < 11:
        return
    width = next((k for k in (10, 8, 6, 4, 2) if t[k] - t[0] < 1.6), None)
    if width is None:
        return
    for start in range(0, len(t) - width, width):
        end = start + width
        bias = state.observe(
            poses[start : end + 1],
            raw_rotation[start : end + 1],
            lambda i: image(start + i),
        )
        if bias is not None:
            yield end, bias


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


def apply_heading(
    poses, stamps, omega, body_from_camera, updates, *, interpolation="hold"
):
    """Replay heading only, preserving the graph prefix and local body steps."""
    out = poses.copy()
    updates = list(updates)
    if not updates:
        return out
    indices, biases = zip(*updates)
    if indices[0] < 0 or indices[-1] >= len(poses) or np.any(np.diff(indices) <= 0):
        raise ValueError("Bias updates must use increasing, valid pose indices")
    times = poses[list(indices), 0]
    first = indices[0]
    if first == len(poses) - 1:
        return out
    suffix = poses[first:]
    r = Rotation.from_quat(suffix[:, 4:8])
    # For hold mode the first bias also corrects the left sample of the first interval.
    if interpolation == "hold":
        times[0] = min(times[0], stamps[0])
    g = r[0] * integrate(
        suffix[:, 0],
        stamps,
        omega,
        interpolation=interpolation,
        bias_times=times,
        biases=biases,
    )
    up = r[0].apply(-body_from_camera[:3, 1])
    fwd = body_from_camera[:3, 2]
    a, b = r.apply(fwd), g.apply(fwd)
    a -= np.outer(a @ up, up)
    b -= np.outer(b @ up, up)
    if min(np.linalg.norm(a, axis=1).min(), np.linalg.norm(b, axis=1).min()) <= 0.4:
        raise ValueError("Heading ill-defined near vertical viewing direction")
    yaw = np.unwrap(np.arctan2(np.cross(a, b) @ up, (a * b).sum(1)))
    h = Rotation.from_rotvec(np.outer(yaw, up)) * r

    def mid(x):
        return x[:-1] * Rotation.from_rotvec(0.5 * (x[:-1].inv() * x[1:]).as_rotvec())

    steps = mid(r).inv().apply(np.diff(suffix[:, 1:4], axis=0))
    out[first + 1 :, 1:4] = suffix[0, 1:4] + np.cumsum(mid(h).apply(steps), axis=0)
    out[first + 1 :, 4:8] = h[1:].as_quat()
    return out
