"""Common sensor displacement x in target camera axes. All models use the same whitening."""

import numpy as np
from proposals import norm

BG = 0.1 / 6400


def point_forms(e, h):
    # q_i(x) = [x,1]' Q_i [x,1], with disparity covariance frozen at H0.
    A = e.A
    b = e.b + np.einsum("nij,j->ni", A, e.arm)
    J = np.concatenate([A, -b[:, :, None]], axis=-1)
    u = e.k[:, None] * np.einsum("nij,j->ni", A, h - e.arm)
    det = 1 + np.sum(u * u, axis=1)
    inv = np.eye(2) - u[:, :, None] * u[:, None, :] / det[:, None, None]
    return np.einsum("nia,nij,njb->nab", J, inv, J), 0.9 / (2 * np.pi * np.sqrt(det))


def qvalue(Q, x):
    y = np.column_stack([x, np.ones(len(x))])
    return np.maximum(0, np.einsum("si,nij,sj->sn", y, Q, y))


def truncate(Q):
    # Remove the entire weakest squared residual, including its right hand side.
    lam, U = np.linalg.eigh(Q[:, :3, :3])
    v = U[:, :, 0]
    width = np.sqrt(np.maximum(lam[:, 0], 0.0))
    b = np.einsum("ni,ni->n", v, Q[:, :3, 3])
    b = np.divide(b, width, out=np.zeros_like(b), where=lam[:, 0] > lam[:, 2] * 1.0e-12)
    z = np.column_stack([v * width[:, None], b])
    return Q - z[:, :, None] * z[:, None, :]


def components(Q, c, starts):
    L = c[None] * (1 + qvalue(Q, starts) / 4) ** -3
    return L / (L.sum(0) + len(starts) * BG)


def compress(Q, c, prob, w, robust=None):
    # Each region can support multiple motions. No per-region translation solve.
    mass = (w[:, None, :] * prob[None, :, :] * c[None, None, :]).reshape(-1, len(c))
    mix = mass.sum(1)
    if robust is not None:
        mass *= np.tile(robust, (len(w), 1))
    weights = mass / np.maximum(mass.sum(1, keepdims=True), 1e-300)
    return np.einsum("rn,nij->rij", weights, Q), mix


class Model:
    def __init__(self, Q, c, power, W=None):
        self.Q, self.c, self.power, self.W = Q, c, power, W
        self.n = len(power)

    def score(self, x):
        q = qvalue(self.Q, x)
        likelihood = self.c[None] * (1 + q / 4) ** -3
        if self.W is None:
            v = likelihood.reshape(len(x), self.n, -1)
            total = BG + v.sum(2)
            grad = (v * (self.power[None, :] / total)[:, :, None]).reshape(q.shape)
        else:
            total = BG + np.einsum("rn,sn->sr", self.W, likelihood)
            grad = likelihood * np.einsum(
                "rn,sr->sn", self.W, self.power[None, :] / total
            )
        return -np.sum(self.power[None, :] * np.log(total), axis=1), grad * 6 / (4 + q)

    def solve(self, starts, h, dt, iters=12, sigma=0.25):
        x = starts.copy()
        for iteration in range(iters):
            _, w = self.score(x)
            M = np.einsum("sn,nij->sij", w, self.Q)
            reg = 7 / (4 * (dt * sigma) ** 2 + norm(x - h) ** 2)
            H = M[:, :3, :3] + reg[:, None, None] * np.eye(3)
            rhs = reg[:, None] * h - M[:, :3, 3]
            x = np.linalg.solve(H, rhs[:, :, None])[:, :, 0]
        loss = self.score(x)[0] + 3.5 * np.log1p(
            norm(x - h) ** 2 / (4 * (dt * sigma) ** 2)
        )
        return x[loss.argmin()], x[0]


def models(e, starts, rng, extra=True):
    Q, c = point_forms(e, starts[0])
    total = e.weight.sum()
    density = np.einsum("r,rn->n", e.weight, e.w)
    yield "points", Model(Q, c, np.full(len(c), total / len(c)))
    yield "density", Model(Q, c, density)
    yield "regional", Model(Q, c, e.weight, e.w)
    flat = np.full((1, len(c)), 1 / len(c))
    pooled = np.array([total])
    # Permute the shapes of the spatial kernels while preserving each point's
    # aggregate influence (including the density correction).
    mixed = e.w[:, rng.permutation(len(c))] * e.weight[:, None]
    mixed *= density[None, :] / mixed.sum(0, keepdims=True)
    power = mixed.sum(1)
    mixed /= power[:, None]
    yield "pooled", Model(Q, c, pooled, flat)
    yield "permuted", Model(Q, c, power, mixed)
    prob = components(Q, c, starts)
    for name, w, powr in [
        ("local", e.w, e.weight),
        ("mixed", mixed, power),
        ("global", flat, pooled),
    ]:
        if not extra and name != "local":
            continue
        F, m = compress(Q, c, prob, w)
        yield name + "3", Model(F, m, powr)
        if name == "local":
            yield "local2", Model(truncate(F), m, powr)
        robust = 4 / (4 + qvalue(Q, starts))
        F, m = compress(Q, c, prob, w, robust)
        yield name + "3r", Model(F, m, powr)
        if name == "local":
            yield "local2r", Model(truncate(F), m, powr)
