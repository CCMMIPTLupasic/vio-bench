"""Offline diagnostic using TWIG RevisionModel.rows and birth on frozen CT3 windows."""

from types import SimpleNamespace

import numpy as np
import torch
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from innovation import integrate
from tools.native_joint.revision_model import RevisionModel

torch.set_num_threads(1)
NAMES = ["m3ed", "ponds", "long", "sand", "spot_easy", "spot_hard"]
MODES = {
    "base": (0.0, 0),
    "split": (1.0, 0),
    "half": (0.5, 0),
    "rot45": (1.0, 45),
    "only5": (1.0, 0),
}
tensor = torch.as_tensor


def norm(x):
    return np.linalg.norm(x, axis=-1)


def skew(v):
    x, y, z = v.T
    a = x * 0
    return np.stack((a, -z, y, z, a, -x, -y, x, a), 1).reshape(-1, 3, 3)


def mv(A, x):
    return np.einsum("nij,nj->ni", A, x)


def mm(A, B):
    return np.einsum("nij,njk->nik", A, B)


def rotations(w, g):
    # SO(3) left Jacobian for additive world-frame rotation-vector corrections.
    X = skew(w)
    l = norm(w)
    a = 0.5 * np.sinc(l / (2 * np.pi)) ** 2
    b = (l - np.sin(l)) / np.maximum(l**3, 1e-30)
    b[l < 1e-4] = 1 / 6
    return mm(Rotation.from_rotvec(w).as_matrix(), g), np.eye(3) + a[
        :, None, None
    ] * X + b[:, None, None] * mm(X, X)


class Graph:
    def __init__(self, a, max_age=9, gate=100.0):
        m = a["meta"]
        use = (a["rho"] > 0) & (m["target"] - m["source"] <= max_age)
        self.i, self.j = [m[k][use].astype(int) for k in ("source", "target")]
        self.age = self.j - self.i
        _, first, self.k = np.unique(
            m["point_id"][use], return_index=True, return_inverse=True
        )
        self.k = self.k.ravel()
        self.rho = a["rho"][use][first].astype(float)
        np.testing.assert_array_equal(self.rho[self.k], a["rho"][use])
        self.time = a["time"]
        self.N = len(self.time)
        self.f = np.diag(a["K"])[:2]
        self.c = a["K"][:2, 2]
        self.rays = np.c_[(a["src"][use] - self.c) / self.f, np.ones(len(self.i))]
        self.gyro = integrate(self.time, a["stamps"], a["rates"]).as_matrix()
        self.cam = np.einsum("nij,jk->nik", self.gyro, a["T"][:3, :3])
        self.sd = 0.5 / float(a["fxB"])
        xy = a["coords"][use].astype(float)
        count = a["count"][use].astype(int)
        self.target = xy[np.arange(len(xy)), count - 1]
        centered = np.nan_to_num(xy - np.nanmean(xy, 1, keepdims=True))
        self.cov = tensor(
            np.eye(2)
            + np.einsum("nki,nkj->nij", centered, centered)
            / np.maximum(count - 1, 1)[:, None, None]
        )
        self.np = 6 * (self.N - 1) + 3
        self.n = self.np + len(self.rho)
        # gyro correction differences + R_body b dt, initial attitude and position fixed.
        D = sp.diags(
            [-np.ones(self.N - 1), np.ones(self.N - 1)],
            [0, 1],
            shape=(self.N - 1, self.N),
        ).tocsr()[:, 1:]
        G = sp.kron(D, sp.csr_matrix(np.c_[np.zeros((3, 3)), np.eye(3)]))
        B = sp.csr_matrix(
            (self.gyro[:-1] * np.diff(self.time)[:, None, None]).reshape(-1, 3)
        )
        self.G = sp.vstack(
            [
                sp.hstack([G, B]) / 0.0015,
                sp.hstack([sp.csr_matrix((3, self.np - 3)), sp.eye(3) / 0.002]),
            ]
        ).tocsr()
        self.prior = self.G.T @ self.G
        idx = np.column_stack(
            (
                (self.i[:, None] - 1) * 6 + np.arange(6),
                (self.j[:, None] - 1) * 6 + np.arange(6),
                self.k + self.np,
            )
        )
        self.index = np.repeat(idx, 2, axis=0).ravel()
        self.mask = self.index >= 0
        self.row = np.repeat(np.arange(2 * len(self.i)), 13)[self.mask]
        self.col = self.index[self.mask]
        self.x0 = self.initial()
        e, z = self.project(self.x0, False)
        self.use = (z > 0.2) & (norm(e) < gate)
        self.flag = tensor(self.use[None])

    def initial(self):
        # Linear camera positions, fixed gyro orientation and measured source disparity.
        i, j = self.i, self.j
        v = self.target - self.c
        A = (
            self.cam[j, :, :2] * self.f - self.cam[j, :, 2:] * v[:, None, :]
        ).transpose(0, 2, 1)
        b = -mv(A, mv(self.cam[i], self.rays))
        J = A * self.rho[self.k, None, None]
        Z = np.zeros_like(J)
        D = self.sparse(np.dstack((J, Z, -J, Z, Z[:, :, :1])))[
            :, np.arange(self.np - 3).reshape(-1, 6)[:, :3].ravel()
        ]
        H = D.T @ D
        p = spsolve(H + sp.eye(H.shape[0]) * 1.0e-6, D.T @ b.ravel()).reshape(-1, 3)
        return np.r_[np.c_[p, p * 0].ravel(), np.zeros(3), self.rho]

    def sparse(self, M):
        return sp.csr_matrix(
            (M.ravel()[self.mask], (self.row, self.col)),
            shape=(len(self.i) * 2, self.n),
        )

    def unpack(self, x):
        states = np.vstack((np.zeros(6), x[: self.np - 3].reshape(-1, 6)))
        return states[:, :3], states[:, 3:], x[self.np :]

    def project(self, x, jac=True):
        p, w, d = self.unpack(x)
        R, L = rotations(w, self.cam)
        u = mv(R[self.i], self.rays)
        tr = p[self.i] - p[self.j]
        rho = d[self.k, None]
        world = u + tr * rho
        ray = mv(R[self.j].transpose(0, 2, 1), world)
        z = ray[:, 2:]
        uv = ray[:, :2] / np.maximum(0.05, z)
        e = self.target - (uv * self.f + self.c)
        if not jac:
            return e, z.ravel()
        D = (
            (R[self.j, :, :2] - R[self.j, :, 2:] * uv[:, None, :]).transpose(0, 2, 1)
            * self.f[None, :, None]
            / np.maximum(z[:, :, None], 0.05)
        )
        A = D * rho[:, :, None]
        U = -mm(mm(D, skew(u)), L[self.i])
        V = mm(mm(D, skew(world)), L[self.j])
        return (
            e,
            np.dstack((A, U)),
            np.dstack((-A, V)),
            mv(D, tr)[:, :, None],
            z.ravel(),
        )

    def model(self, mode):
        # Frozen revisions. Only source stereo exists in this archive.
        n = len(self.i)

        def geometry(*args):
            zero = torch.zeros(n, dtype=torch.float64)
            J = zero[:, None].expand(n, 6)
            return zero, J, J, zero[:, None], zero.bool()

        slam = SimpleNamespace(
            weights=torch.empty(1, 0, 2),
            targets=torch.empty(1, 0, 2),
            predict_target=None,
            remove_factors=None,
        )
        frac, angle = MODES.get(mode, (1.0, 0))
        rule = mode if mode in ("protect_cross", "protect_along") else "split"
        m = RevisionModel(
            slam,
            dict(
                directional_fraction=frac,
                directional_control=angle,
                directional_rule=rule,
                directional_min_age=5 if mode == "only5" or rule != "split" else 0,
            ),
            depth_geometry=geometry,
        )
        m.data_version = m.buffer.version
        m.map_unknown_fraction = 0.0
        m.ii, m.jj, m.kk = map(tensor, [self.i, self.j, self.k])
        m.raw = torch.ones((n, 2))
        m.o = SimpleNamespace(covariance_px2=self.cov)
        m.rho = m.precision = m.extra = torch.zeros(n, dtype=torch.float64)
        m.gradient = torch.zeros((n, 2), dtype=torch.float64)
        return m

    def linearize(self, m, x):
        e, A, B, D, z = self.project(x)
        r, I, J, Z, w = m.rows(
            None, None, None, *[tensor(y[None]) for y in (e, A, B, D)], self.flag
        )
        w = w[0, :, :2, 0].numpy()
        jac = self.sparse(np.dstack([a[0, :, :2, :].numpy() for a in (I, J, Z)]))
        d = x[self.np :]
        pr = m.birth(
            torch.arange(len(d)),
            tensor(d),
            tensor(self.rho),
            tensor(np.full_like(d, self.sd**-2)),
        ).numpy()
        return r[0, :, :2, 0].numpy(), jac, w, pr

    def energy(self, m, x):
        r, z = self.project(x, False)
        if np.any((z <= 0.05) & m.pixel_support.numpy()) or np.min(x[self.np :]) <= 0:
            return np.inf
        white = (m.M[:, :, :2] @ tensor(r)[:, :, None])[:, :, 0]
        cost, _ = m._visual_loss(white, m.dims)
        if m.membership is not None:
            cost = cost * m.membership
        return (
            cost.sum().item()
            + 2.5 * np.log1p(((x[self.np :] - self.rho) / self.sd) ** 2 / 4).sum()
            + 0.5 * np.sum((self.G @ x[: self.np]) ** 2)
        )

    def step(self, x, r, J, w, pr):
        k = self.np
        JtW = J.T @ sp.diags(w.ravel())
        normal = (JtW @ J).tocsr()
        b = JtW @ r.ravel()
        b[:k] -= self.prior @ x[:k]
        b[k:] += pr * (self.rho - x[k:])
        E = normal[:k, k:]
        Q = 1 / (normal.diagonal()[k:] + pr)
        S = normal[:k, :k] + self.prior - E @ sp.diags(Q) @ E.T
        dx = spsolve(
            S.tocsc() + sp.eye(k, format="csc") * 1.0e-5, b[:k] - E @ (Q * b[k:])
        )
        return np.r_[dx, Q * (b[k:] - E.T @ dx)]

    def solve(self, mode, iters=16):
        m = self.model(mode)
        m.membership = tensor(self.confidence)
        x = self.x0.copy()
        for it in range(iters):
            r, J, w, pr = self.linearize(m, x)
            dx = self.step(x, r, J, w, pr)
            initial = self.energy(m, x)
            for k in range(12):
                cand = x + (2.0**-k) * dx
                cand[self.np :] = np.clip(cand[self.np :], 1e-3, 10.0)
                if self.energy(m, cand) <= initial:
                    break
            else:
                k = None
                break
            x = cand
            if it == 23:
                self.at24 = x.copy()
            if norm(dx) < 1.0e-6:
                break
        r, J, w, pr = self.linearize(m, x)
        assert np.isfinite(x).all()
        return x, dict(
            iters=it + 1,
            valid=int(m.pixel_support.sum()),
            last_step=float(norm(dx)),
            alpha=0.0 if k is None else 2.0**-k,
            **self.support(w, r, m.pixel_support.numpy()),
        )

    def support(self, w, r, valid):
        idx = (self.age >= 5) & valid
        # Native small-residual precision is (nu+2)/nu for pixel-only rows.
        f = w[idx] / 1.5
        if not len(f):
            return dict(long_n=0, half_any=0, half_both=0, mass=0.0, effective=0.0)
        return dict(
            long_n=len(f),
            half_any=int(sum(f.max(1) >= 0.5)),
            half_both=int(sum(f.min(1) >= 0.5)),
            mass=float(f.mean()),
            effective=float(f.sum() ** 2 / np.sum(f * f) / 2),
        )
