"""Causal rectified stereo zero-point estimation using tracked bearings and gyro rotations."""

from collections import deque

import numpy as np


def solve_pair(
    A,
    B,
    disparity,
    K,
    rotation,
    *,
    parallax=6.0,
    noise=0.3,
    flow=0.6,
    correct_rotation=False,
    min_points=20,
    iters=7,
    model="stereo",
    z_floor=0.00618,
    z_quad=0.00330,
    field_width=None,
):
    """Fit translation and one disparity zero point to a pair of views.

    With x and y normalized rays in the first and second view, the projected
    residual is F[I|-y] (R x + (d+b) t/fB). Whiten along and across the
    projected translation separately. Constant disparity has no offset
    information after eliminating translation. For "stereo" the input and result
    are in pixels. Both RGB-D modes take inverse metres as input. The output
    adds to optical Z in metres ("z") or to inverse Z in 1/m ("inverse").
    By default return (bias, curvature). Curvature is a local information
    proxy. With field_width in pixels return ([bias, horizontal slope], curvature).
    The slope refers to one half image width in the original pixel coordinates.
    """
    A, B, disparity, K, rotation = [
        np.asarray(x, dtype=float) for x in (A, B, disparity, K, rotation)
    ]
    if (
        A.ndim != 2
        or A.shape[1] != 2
        or B.shape != A.shape
        or disparity.shape != (len(A),)
        or K.shape != (3, 3)
        or rotation.shape != (3, 3)
        or min(K[0, 0], K[1, 1]) <= 0
        or not np.isfinite(K).all()
        or not np.isfinite(rotation).all()
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.0e-5)
        or np.linalg.det(rotation) < 0
    ):
        raise ValueError("Malformed camera, rotation or correspondence array")
    if (
        min_points < 6
        or iters < 1
        or min(noise, flow, z_floor, z_quad) <= 0
        or parallax <= 0
        or not np.isfinite([noise, flow, z_floor, z_quad, parallax]).all()
    ):
        raise ValueError("Invalid calibration noise or support parameters")
    if model not in ("stereo", "z", "inverse"):
        raise ValueError("Invalid depth model")
    if field_width is not None:
        if (
            model != "stereo"
            or correct_rotation
            or not np.isfinite(field_width)
            or field_width < 2
        ):
            raise ValueError(
                "A horizontal field requires rectified stereo, fixed rotation and a valid width"
            )
    if len(A) < min_points:
        return None
    f = np.diag(K)[:2]
    x = ((A - K[:2, 2]) / f) @ rotation[:, :2].T + rotation[:, 2]
    y = (B - K[:2, 2]) / f
    z = (x[:, :2] - x[:, 2:] * y) * f
    k = (
        np.isfinite(z).all(1)
        & (np.linalg.norm(z, axis=1) > parallax)
        & (disparity > 0)
        & np.isfinite(disparity)
    )
    if k.sum() < min_points:
        return None
    d = disparity[k].astype(float)
    # For RGB-D the input `disparity` is measured inverse Z (1/m). Optimize in
    # dimensionless steps of 10 cm or 0.01 inverse metres and return SI units.
    unit = {"stereo": 1.0, "inverse": 0.01, "z": 0.10}[model]
    if model != "stereo":
        metres = 1.0 / d
        noise = 100.0 * np.hypot(z_floor * d * d, z_quad)
        d = 100.0 * d
    if np.ptp(np.percentile(d, [15, 85])) < 1.0:
        return None
    x = x[k]
    y = y[k]
    z = z[k]
    M = np.zeros((len(d), 2, 3))
    M[:, 0, 0] = f[0]
    M[:, 1, 1] = f[1]
    M[:, :, 2] = -y * f
    if field_width is not None:
        abscissa = (2 * A[k, 0] + 1) / field_width - 1
        return _horizontal_field(M, z, d, abscissa, min_points, iters, noise, flow)
    if correct_rotation:
        W = np.zeros((len(d), 3, 3))
        W[:, 0, 1] = x[:, 2]
        W[:, 0, 2] = -x[:, 1]
        W[:, 1, 2] = x[:, 0]
        W -= W.transpose(0, 2, 1).copy()
        L = (M @ W) / f.mean()
        prior = np.diag([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
        omega = np.zeros(3)
    else:
        prior = np.zeros((4, 4))
    # Initialize with bounded influence, including observations with small disparities.
    weights = 1.0 / (d * d + 4.0)
    b = 0.0
    D = M * d[:, None, None]
    H = np.einsum("ijk,ijl,i->kl", D, D, weights)
    g = -np.einsum("ijk,ij,i->k", D, z, weights)
    try:
        t = np.linalg.solve(H, g)
    except np.linalg.LinAlgError:
        return None
    for j in range(iters):
        u = M @ t
        if model == "z":
            if np.min(metres + b * unit) <= 0.10:
                return None
            corrected = 100.0 / (metres + b * unit)
            derivative = -unit * corrected**2 / 100.0
            u_b = u * derivative[:, None]
        else:
            corrected = d + b
            u_b = u
        D = M * corrected[:, None, None]
        r = z + u * corrected[:, None]
        if correct_rotation:
            r = r + L @ omega
            J = np.concatenate([D, L, u_b[:, :, None]], axis=-1)
            state = np.r_[t, omega, b]
        else:
            J = np.concatenate([D, u_b[:, :, None]], axis=-1)
            state = np.r_[t, b]
        # Woodbury form of (sigma_u^2 I + sigma_d^2 uu^T)^-1
        uu = noise**2 / (flow**2 + noise**2 * (u * u).sum(1))
        wr = (r - u * (uu * (u * r).sum(1))[:, None]) / (flow**2)
        wJ = (J - np.einsum("ij,ik,i->ijk", u, np.einsum("ij,ijk->ik", u, J), uu)) / (
            flow**2
        )
        r2 = (r * wr).sum(1)
        w = 1 / (1 + r2 / (16 if j < 2 else 4))
        H = np.einsum("ijk,ijl,i->kl", J, wJ, w) + prior
        g = -np.einsum("ijk,ij,i->k", J, wr, w) - prior @ state
        try:
            v = np.linalg.solve(H[:-1, :-1], H[:-1, -1])
            info = H[-1, -1] - v @ H[:-1, -1]
            if info < 0.1:
                return None
            delta = np.clip((g[-1] - v @ g[:-1]) / info, -1.5, 1.5)
            step = np.linalg.solve(H[:-1, :-1], g[:-1] - H[:-1, -1] * delta)
        except np.linalg.LinAlgError:
            return None
        b += delta
        t += step[:3]
        if correct_rotation:
            omega += step[3:]
        if abs(b) > 6:
            return None
    if not np.isfinite(b) or (r2 < 9).sum() < min_points or info < 1:
        return None
    return float(b * unit), float(info / unit**2)


def _horizontal_field(M, z, d, U, min_points, iters, noise, flow):
    """Eliminate translation and test both eigenvalues of the remaining 2x2 system."""
    if np.ptp(np.percentile(U, [15, 85])) < 0.4:
        return None
    field = np.c_[np.ones(len(U)), U]
    wr = 1 / np.sqrt(d**2 + 4)
    t = np.linalg.lstsq(
        (M * (d * wr)[:, None, None]).reshape(-1, 3),
        -(z * wr[:, None]).flatten(),
        rcond=None,
    )[0]
    b = np.zeros(2)
    for it in range(iters):
        a = d + field @ b
        u = M @ t
        r = z + u * a[:, None]
        J = np.concatenate(
            [M * a[:, None, None], u[:, :, None] * field[:, None, :]], axis=2
        )
        W = (
            np.eye(2)[None]
            - u[:, :, None]
            * u[:, None, :]
            / ((flow / noise) ** 2 + np.sum(u * u, axis=1))[:, None, None]
        ) / flow**2
        res = np.einsum("ij,ijk,ik->i", r, W, r)
        W = W / (1 + res / (16 if it < 2 else 4))[:, None, None]
        H = np.einsum("ijk,ijl->kl", J, W @ J)
        g = -np.einsum("ijk,ij->k", J, np.einsum("ijk,ik->ij", W, r))
        try:
            V = np.linalg.solve(H[:3, :3], H[:3, 3:])
            S = H[3:, 3:] - H[3:, :3] @ V
            if np.min(np.linalg.eigvalsh(S)) < 0.1:
                return None
            delta = np.clip(np.linalg.solve(S, g[3:] - V.T @ g[:3]), -1.5, 1.5)
            t += np.linalg.solve(H[:3, :3], g[:3] - H[:3, 3:] @ delta)
            b += delta
        except np.linalg.LinAlgError:
            return None
        if np.max(abs(b)) > 6:
            return None
    if np.min(np.linalg.eigvalsh(S)) < 1 or (res < 9).sum() < min_points:
        return None
    return b, float(np.min(np.linalg.eigvalsh(S)))


class OnlineOffset:
    """One vote per time block, bounded memory. No change until there is geometric support."""

    def __init__(self, horizon=10.0, minimum=4, *, max_abs=4.0, smooth=1.0):
        if not (
            horizon > 0
            and minimum >= 1
            and max_abs > 0
            and 0 < smooth <= 1
            and np.isfinite([horizon, minimum, max_abs, smooth]).all()
        ):
            raise ValueError("Invalid filter parameters")
        self.history = deque()
        self.horizon = horizon
        self.minimum = minimum
        self.last = -np.inf
        self.b = 0.0
        self.smooth = smooth
        self.bound = max_abs

    def update(self, t, estimates):
        if not np.isfinite(t) or t <= self.last:
            raise ValueError("Expected increasing acquisition times")
        self.last = t
        values = [
            p[0]
            for p in estimates
            if p is not None and np.isfinite(p).all() and p[1] > 0
        ]
        while self.history and self.history[0][0] < t - self.horizon:
            self.history.popleft()
        if values:
            self.history.append((t, float(np.median(values))))
            if len(self.history) >= self.minimum:
                new = np.clip(
                    np.median([v for _, v in self.history]), -self.bound, self.bound
                )
                self.b += self.smooth * (new - self.b)
        return float(self.b)


def residuals(A, B, z, h, K):
    """Split depth-supported temporal matches into independent fit and validation points."""
    if len(A) < 30:
        return np.empty((0, 2))
    if (
        A.shape != B.shape
        or A.shape != (len(z), 2)
        or z.shape != h.shape
        or z.ndim != 1
        or not (
            np.isfinite(A).all()
            and np.isfinite(B).all()
            and np.isfinite(h).all()
            and np.isfinite(z).all()
        )
        or min(z.min(), h.min()) <= 0
    ):
        raise ValueError("Need finite positive depths in both views")
    X = (A - K[:2, 2]) / np.diag(K)[:2]
    Y = (B - K[:2, 2]) / np.diag(K)[:2]
    P = np.c_[X, np.ones(len(X))] * z[:, None]
    Q = np.c_[Y, np.ones(len(Y))] * h[:, None]

    train = np.arange(len(P)) % 2 == 0
    c = P[train]
    v = Q[train]
    w = np.ones(len(c))
    for _ in range(4):
        w /= w.sum()
        a = w @ c
        b = w @ v
        U, _, V = np.linalg.svd((c - a).T @ (w[:, None] * (v - b)))
        U[:, -1] *= np.sign(np.linalg.det(U @ V))
        F = U @ V
        offset = b - a @ F
        error = np.linalg.norm(c @ F + offset - v, axis=1)
        w = 1 / ((0.01 + 0.005 * z[train] ** 2) ** 2 + error**2)
    test = ~train
    return np.c_[z[test], (P[test] @ F + offset - Q[test])[:, 2]]


class DepthScatter:
    """Estimate effective per-view Z scatter, assuming independent errors of similar size."""

    def __init__(self):
        self.items = deque(maxlen=80)
        self.n = 0
        self.params = None

    def add(self, errors):
        if len(errors) < 15:
            return
        self.items.append(errors)
        self.n += 1
        if self.n < 10 or self.n % 10:
            return
        z, r = np.concatenate(list(self.items)).T
        x = []
        y = []
        for lo, hi in zip(
            (0.3, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0),
            (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0),
        ):
            w = (z >= lo) & (z < hi)
            if w.sum() < 50:
                continue
            x.append(np.median(z[w]))
            y.append(np.percentile(abs(r[w]), 68.27) / np.sqrt(2.0))
        if len(x) < 4 or x[-1] < 1.8 * x[0]:
            return
        x, y = np.array(x), np.maximum(y, 1.0e-4)
        # Find a^2, c^2 by robust least squares on relative variances.
        A = np.c_[np.ones_like(x), x**4] / y[:, None] ** 2
        w = np.ones(len(y))
        for _ in range(4):
            params = np.linalg.lstsq(A * w[:, None], w, rcond=None)[0]
            w = 1.0 / np.hypot(1.0, (A @ params - 1.0) / 0.5)
        a, c = np.sqrt(np.maximum(0.0, params))
        if not (a > 0 or c > 0):
            return
        self.params = (float(np.clip(a, 0.001, 0.1)), float(np.clip(c, 0.0001, 0.05)))


def z_sigma(z, params):
    if params is None:
        return 0.03 + 0.02 * z
    return np.hypot(params[0], params[1] * z * z)


def relative_rotation(t0, t1, stamps, omega, T):
    from scipy.spatial.transform import Rotation

    lo = np.searchsorted(stamps, t0, side="right") - 1
    hi = np.searchsorted(stamps, t1, side="left")
    if lo < 0 or t1 <= t0 or hi <= lo or t1 - stamps[hi - 1] > 0.05:
        return None
    dt = np.diff(np.r_[t0, stamps[lo + 1 : hi], t1])
    if dt.max() > 0.05:
        return None
    matrices = Rotation.from_rotvec(omega[lo:hi] * dt[:, None]).as_matrix()
    U = T[:3, :3]
    R = U.T
    for M in matrices:
        R = R @ M
    return (R @ U).T


class PacketCalibrator:
    """Optional correction of raw two-step TWIG packet rows before the metric solve.

    One instance per camera stream. Each time block contributes one median vote.
    Rotations map camera rays from k to k+1, in the rectified camera axes.
    A gyro gap should be passed as None. Reusing an already corrected map is invalid.
    """

    def __init__(self, K, *, model, fb=None, field_width=None):
        self.K = np.array(K, dtype=float, copy=True)
        if (
            self.K.shape != (3, 3)
            or not np.isfinite(self.K).all()
            or min(self.K[0, 0], self.K[1, 1]) <= 0
        ):
            raise ValueError("Expected pinhole intrinsics")
        if model not in ("stereo", "z", "inverse"):
            raise ValueError("Specify depth measurement domain")
        if model == "stereo":
            if fb is None or not np.isfinite(fb) or fb <= 0:
                raise ValueError("Positive fB required for stereo")
        elif fb is not None:
            raise ValueError("Do not supply an assumed fB for registered depth")
        self.slope = None
        self.field_width = field_width
        if field_width is not None:
            if model != "stereo" or not np.isfinite(field_width) or field_width < 2:
                raise ValueError("Only rectified stereo supports an image width")
            self.slope = OnlineOffset(horizon=30, minimum=8, max_abs=1.0)
        self.scale = float(fb) if model == "stereo" else 1.0
        self.model = model
        self.options = (
            dict(field_width=field_width)
            if model == "stereo"
            else dict(model=model, correct_rotation=True, parallax=3.0, min_points=15)
        )
        self.filter = (
            OnlineOffset()
            if model == "stereo"
            else OnlineOffset(
                horizon=30.0, minimum=8, max_abs=0.25 if model == "z" else 0.04
            )
        )

    def update(self, rows, clock, rotations, *, already_corrected=False):
        """Return (valid corrected packet, current correction) without editing the input.

        Rows contain start and end indices in 0..2, two pixels, and source inverse Z.
        Call once after both image intervals have arrived, in acquisition order.
        """
        if already_corrected:
            raise ValueError("Expected uncorrected inverse depth")
        rows = np.asarray(rows, dtype=float)
        clock = np.asarray(clock, dtype=float)
        if (
            clock.shape != (3,)
            or not np.isfinite(clock).all()
            or np.any(np.diff(clock) <= 0)
            or len(rotations) != 2
        ):
            raise ValueError("Expected one consecutive triplet and two rotations")
        if (
            rows.ndim != 2
            or rows.shape[1] != 7
            or not np.isfinite(rows).all()
            or not np.isin(rows[:, :2], [0, 1, 2]).all()
            or not (np.abs(rows[:, 0] - rows[:, 1]) == 1).all()
            or np.any(rows[:, 6] <= 0)
        ):
            raise ValueError(
                "Expected supported adjacent tracks and positive inverse Z"
            )
        estimates = []
        for j, R in enumerate(rotations):
            if R is None:
                continue
            R = np.asarray(R, dtype=float)
            for start, end, rot in [(j, j + 1, R), (j + 1, j, R.T)]:
                q = rows[(rows[:, 0] == start) & (rows[:, 1] == end)]
                estimates.append(
                    solve_pair(
                        q[:, 2:4],
                        q[:, 4:6],
                        q[:, 6] * self.scale,
                        self.K,
                        rot,
                        **self.options,
                    )
                )
        if self.slope is not None:
            valid = [item for item in estimates if item is not None]
            slope = self.slope.update(
                float(clock[-1]), [(v[1], score) for v, score in valid]
            )
            estimates = [(v[0], score) for v, score in valid]
        b = self.filter.update(float(clock[-1]), estimates)
        out = rows.copy()
        if self.model == "z":
            z = 1.0 / out[:, 6] + b
            keep = z > 0.10
            out = out[keep]
            out[:, 6] = 1.0 / z[keep]
        else:
            offset = b
            if self.slope is not None:
                offset = b + slope * ((2 * out[:, 2] + 1) / self.field_width - 1)
            out[:, 6] += offset / self.scale
        return out[out[:, 6] > 1.0e-5], b

    def observe(self, rows, clock, stamps, omega, T):
        """Use left-held angular rates in rad/s up to the last acquisition time only."""
        if len(clock) != 3:
            raise ValueError("Expected three exposure timestamps")
        rotations = [
            relative_rotation(a, b, stamps, omega, T) for a, b in zip(clock, clock[1:])
        ]
        return self.update(rows, clock, rotations)
