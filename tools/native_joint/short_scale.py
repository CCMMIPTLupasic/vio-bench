"""One displacement length per adjacent stereo pair, camera centres in metres."""

import numpy as np


def skew(x):
    a, b, c = x.T
    z = np.zeros_like(a)
    return np.stack((z, -c, b, c, z, -a, -b, a, z), 1).reshape(-1, 3, 3)


def measure(rows, K, fb, R, calibrate=False):
    """R maps camera 1 to 0. rows contain direction, pixels and source inverse depth."""
    if len(rows) < 8:
        return 0.0, 0.0
    f = np.diag(K)[:2]
    c = K[:2, 2]
    ray = np.c_[(rows[:, 2:4] - c) / f, np.ones(len(rows))]
    B = np.zeros((len(rows), 2, 3))
    B[:, :, :2] = np.diag(f)
    B[:, :, 2] = c - rows[:, 4:6]
    fw = rows[:, 0] == 0
    ray[~fw] = np.einsum("ij,kj->ik", ray[~fw], R)
    B[fw] = B[fw] @ R.T
    y = -np.einsum("nij,nj->ni", B, ray)
    B[fw] *= -1.0
    J = np.concatenate([B * rows[:, 6, None, None], -B @ skew(ray)], axis=2)
    x = np.zeros(7)
    prior = np.diag([1e-6] * 3 + [0.0015**-2] * 3 + [0.5**-2])
    for it in range(6):
        # Approximate errors in variables. Whiten along the disparity derivative.
        h = B @ x[:3] * (0.5 / fb)
        a = np.linalg.norm(h, axis=1)
        unit = h / np.maximum(a[:, None], 1.0e-10)
        W = (
            np.eye(2)
            - (1.0 - 0.7 / np.hypot(0.7, a))[:, None, None]
            * unit[:, :, None]
            * unit[:, None, :]
        ) / 0.7
        U = np.concatenate((J, (h * 2 * calibrate)[:, :, None]), axis=2)
        U[:, :, :3] += B * x[-1] / fb
        target = y + 2 * h * x[-1] * calibrate
        r = np.einsum("nij,nj->ni", W, U @ x - target)
        weight = 1 / (1 + (r * r).sum(1) / (36.0 if it < 2 else 4.0))
        A = (W @ U).reshape(-1, 7)
        b = np.einsum("nij,nj->ni", W, target).ravel()
        AT = A.T * np.repeat(weight, 2)
        H = prior + np.einsum("ij,jk->ik", AT, A)
        x = np.linalg.solve(H, np.einsum("ij,j->i", AT, b))
    d = np.linalg.norm(x[:3])
    if d < 1.0e-6:
        return 0.0, 0.0
    u = x[:3] / d
    var = np.einsum("i,ij,j", u, np.linalg.inv(H)[:3, :3], u)
    # Correlated matching errors, shared stereo input and pixel noise floor.
    var = var * max(1.0, weight.sum() / 60.0) + (0.02 * d) ** 2 + 0.0015**2
    return d, var**-0.5


def corners(image, rho):
    """Match the packet frontend's tile-independent point budget."""
    import cv2

    pts = cv2.goodFeaturesToTrack(image, 700, 0.005, 10, blockSize=5)
    u = pts[:, 0].astype(float) if pts is not None else np.empty((0, 2))
    u = u[(u > 14).all(1) & (u < np.array(image.shape[::-1]) - 14).all(1)]
    depth = rho[tuple(u.astype(int).T[::-1])]
    ok = np.isfinite(depth) & (depth > 0.0)
    return image, u[ok], depth[ok]


class ShortScale:
    """One local length fit per arrival, only consecutive camera IDs are joined."""

    def __init__(self, K, T_imu_cam, stamps, rates, fb):
        self.K = K
        self.Rbc = T_imu_cam[:3, :3]
        self.stamps = stamps
        self.rates = rates
        self.fb = fb
        self.prev = None
        self.pairs = {}
        self.measured = 0
        self.usable = 0

    def push(self, k, t, image, rho):
        from .motion_bias import integrate
        from .packet_scale import track_rows

        curr = corners(image, rho)
        if self.prev is not None:
            last, start, prev = self.prev
            if last + 1 != k or t <= start:
                raise ValueError("Expected consecutive cameras in time order")
            # Only integrate IMU samples already available at this exposure.
            lo = max(0, self.stamps.searchsorted(start, "right") - 1)
            hi = self.stamps.searchsorted(t, "right")
            if lo < hi and self.stamps[lo] <= start and t - self.stamps[hi - 1] <= 0.05:
                rot = integrate(
                    np.array([start, t]), self.stamps[lo:hi], self.rates[lo:hi]
                )
                R = self.Rbc.T @ rot.as_matrix()[-1] @ self.Rbc
                rows = np.vstack(
                    [
                        track_rows(l[0], r[0], l[1], l[2], i, 1 - i)
                        for i, (l, r) in enumerate([(prev, curr), (curr, prev)])
                    ]
                )
                obs = measure(rows, self.K, self.fb, R, True)
                self.pairs[k] = obs
                self.measured += 1
                self.usable += int(obs[1] > 0.0)
            self.pairs.pop(k - 64, None)
        self.prev = k, t, curr

    def active(self, slam, fixed, n):
        start = max(0, fixed - 1)
        ids = slam.tstamps_[start : fixed + n]
        if hasattr(ids, "detach"):
            ids = ids.detach().cpu().numpy()
        ids = np.asarray(ids)
        if (
            ids.shape != (fixed + n - start,)
            or ids.dtype.kind not in "iu"
            or np.any(ids[1:] <= ids[:-1])
        ):
            raise ValueError("Invalid retained camera IDs")
        obs = [
            self.pairs.get(int(b), (0.0, 0.0)) if b == a + 1 else (0.0, 0.0)
            for a, b in zip(ids, ids[1:])
        ]
        if not any(w > 0 for _, w in obs):
            return None
        return LengthTerms(start, fixed, n, obs)


class LengthTerms:
    """Cauchy loss for camera centre distances, native left updates to T_cw."""

    def __init__(self, start, fixed, n, obs):
        self.start, self.fixed, self.n = start, fixed, n
        self.obs = obs

    def evaluate(self, poses, *, system=False):
        import torch

        T = poses[:, self.start : self.fixed + self.n].inv().matrix()[0]
        step = T[1:, :3, 3] - T[:-1, :3, 3]
        d = torch.linalg.vector_norm(step, dim=1)
        target, inv_sd = d.new_tensor(self.obs).unbind(1)
        r = (d - target) * inv_sd
        if not system:
            return 2 * torch.log1p(r.square() / 4).sum()
        w = torch.rsqrt(1 + r.square() / 4)
        g = step * (w * inv_sd / d.clamp_min(1.0e-10))[:, None]
        # d centre / d local translation = -R_wc, rotation alone keeps it fixed.
        J = T.new_zeros((len(step), len(T), 6))
        i = torch.arange(len(step), device=T.device)
        J[i, i, :3] = torch.einsum("bi,bij->bj", g, T[:-1, :3, :3])
        J[i, i + 1, :3] = -torch.einsum("bi,bij->bj", g, T[1:, :3, :3])
        J = J[:, self.fixed - self.start :].reshape(len(step), 6 * self.n)
        return J, w * r

    def add(self, poses, S, y):
        J, r = self.evaluate(poses, system=True)
        H = (J.T @ J).reshape(self.n, 6, self.n, 6).permute(0, 2, 1, 3)
        return S + H[None], y - (J.T @ r).reshape_as(y)
