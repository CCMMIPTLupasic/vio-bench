"""Experimental long-horizon heading regularizer for native gyro/depth BA.

A separate motion-only pass supplies bias observations. Its integrated gyro
course has an arbitrary gauge, aligned at the first calibration pose.
The factor constrains one drift mode per window, not every pixel or yaw.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def heading_error(Rwc, target, up):
    """Signed yaw in the tangent plane, differentiated in camera-left coordinates."""
    a = Rwc[:, :, 2]
    h = a - np.outer(a @ up, up)
    norm2 = (h*h).sum(1)
    if np.min(norm2) < .16:
        raise ValueError("Forward direction too close to vertical")
    angle = np.arctan2(np.cross(target, h) @ up, (target*h).sum(1))
    grad = np.cross(up, h) / norm2[:, None]
    local = np.einsum("ni,nij->nj", grad, Rwc)
    return angle.mean(), np.column_stack((local[:, 1], -local[:, 0], np.zeros(len(a)))) / len(a)


class CourseFactor:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.t = data['times']
            self.b = data['bias']
            self.clock = data['clock']
            self.target = data['forward']
            self.up = data['up']
            self.sigma = float(data['sigma'])
            self.strength = float(data['strength'])
        if (len(self.t) < 1 or len(self.clock) < 1 or self.b.shape != (len(self.t), 3)
                or self.target.shape != (len(self.clock), 3) or self.up.shape != (3,)
                or np.any(np.diff(self.t) <= 0) or np.any(np.diff(self.clock) <= 0)
                or abs(np.linalg.norm(self.up)-1) > 1e-6 or self.sigma <= 0
                or self.strength <= 0 or not np.isfinite(np.r_[self.t, self.b.ravel(), self.clock,
                    self.target.ravel(), self.up, self.sigma, self.strength]).all()):
            raise ValueError("Invalid motion reference")
        self.calls = 0

    def prior(self, now, original, variance):
        i = self.t.searchsorted(now, side='right') - 1
        if i < 0:
            return original, variance
        return self.b[i], self.sigma**2

    def add(self, H, rhs, damping, times, Tcw, fixedp):
        """Add one rank-one penalty, weighted relative to local damped curvature."""
        from scipy.spatial.transform import Rotation
        first = max(fixedp, times.searchsorted(self.clock[0]))
        if first >= len(times):
            return lambda alpha, dx: 0.
        tv = times[first:]
        idx = self.clock.searchsorted(tv-2e-6)
        if idx[-1] >= len(self.clock) or max(abs(self.clock[idx]-tv)) > 2e-6:
            raise ValueError("Motion reference must cover retained pose times")
        target = self.target[idx]
        Rwc = Tcw[first:, :3, :3].transpose(0, 2, 1)
        error, grad = heading_error(Rwc, target, self.up)
        J = np.zeros(len(rhs))
        J[:-3].reshape(-1, 6)[first-fixedp:, 3:] = grad
        K = H.copy()
        K[:-3, :-3] += damping
        variance = J @ cho_solve(cho_factor((K+K.T)*.5), J)
        if variance <= 0 or not np.isfinite(variance):
            raise ValueError("Invalid heading curvature")
        weight = self.strength / variance
        H += weight * np.outer(J, J)
        rhs -= weight * error * J
        self.calls += 1
        self.last = dict(steps=self.calls, sigma_rad=float(weight**-.5), residual_rad=float(error))

        def energy(alpha, dx):
            if alpha == 0:
                return .5*weight*error**2
            theta = dx.reshape(-1, 6)[first-fixedp:, 3:]
            updated = Rwc @ Rotation.from_rotvec(-alpha*theta).as_matrix()
            return .5*weight*heading_error(updated, target, self.up)[0]**2
        return energy


def write_reference(path, poses, camera_times, stamps, rates, updates, body_from_camera,
                    *, sigma=.0008, strength=.05, interpolation="hold"):
    """Build the frozen second-pass target from motion updates and full camera times.

    poses contains published body poses, possibly a subset of camera_times.
    Keys in updates are indices in poses. The first update fixes the heading gauge.
    """
    from scipy.spatial.transform import Rotation
    from .motion_bias import integrate

    if not len(updates):
        raise ValueError("No motion calibration available")
    indices, biases = zip(*updates)
    bias = np.asarray(biases)
    if indices[0] < 0 or indices[-1] >= len(poses) or np.any(np.diff(indices) <= 0):
        raise ValueError("Invalid bias update order")
    times = poses[list(indices), 0]
    clock = camera_times[(camera_times >= times[0]-2e-6) & (camera_times <= stamps[-1])]
    if not len(clock) or abs(clock[0]-times[0]) > 2e-6 or np.any(np.diff(clock) <= 0):
        raise ValueError("Missing or non-monotone reference camera stamps")
    initial = Rotation.from_quat(poses[indices[0], 4:])
    starts = times.copy()
    if interpolation == "hold":
        starts[0] = min(starts[0], stamps[0])
    g = initial * integrate(clock, stamps, rates, interpolation=interpolation,
                            bias_times=starts, biases=bias)
    np.savez(path, times=times, bias=bias, clock=clock, forward=g.apply(body_from_camera[:3, 2]),
             up=initial.apply(-body_from_camera[:3, 1]), sigma=sigma, strength=strength)


def retain_tilt(original, joint, first, body_from_camera):
    """Diagnostic replay with initial tilt, joint heading and joint local steps."""
    from scipy.spatial.transform import Rotation
    if (original.shape != joint.shape or not np.array_equal(original[:, 0], joint[:, 0])
            or not 0 <= first < len(original)):
        raise ValueError("Both trajectories must cover the same pose times and anchor")
    a = Rotation.from_quat(original[:, 4:])
    b = Rotation.from_quat(joint[:, 4:])
    up = a[first].apply(-body_from_camera[:3, 1])
    forward = body_from_camera[:3, 2]
    f, g = a.apply(forward), b.apply(forward)
    f -= np.outer(f @ up, up)
    g -= np.outer(g @ up, up)
    if min(np.linalg.norm(f, axis=1).min(), np.linalg.norm(g, axis=1).min()) <= .4:
        raise ValueError("Heading ill-defined near vertical viewing direction")
    yaw = np.arctan2(np.cross(f, g) @ up, (f*g).sum(1))
    h = Rotation.from_rotvec(np.outer(yaw, up))*a

    def mid(x):
        return x[:-1]*Rotation.from_rotvec(.5*(x[:-1].inv()*x[1:]).as_rotvec())

    local = mid(b).inv().apply(np.diff(joint[:, 1:4], axis=0))
    out = joint.copy()
    out[:, 4:] = h.as_quat()
    out[1:, 1:4] = joint[0, 1:4] + np.cumsum(mid(h).apply(local), axis=0)
    return out
