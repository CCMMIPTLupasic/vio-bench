"""Smooth local mixtures over projections of a common displacement."""

import numpy as np
from scipy.optimize import minimize
from proposals import design, norm


class Evidence:
    def __init__(self, a, source="joint", side=80.0, sigma=1.0, sd=0.5):
        keys = ["ct", "short"] if source == "joint" else [source]
        tracks = np.vstack([a[k] for k in keys])
        self.arm = a["R"] @ a["lever"] - a["lever"]
        self.A, self.b = design(tracks, a["K"], a["R"])
        self.k = sd / (a.get("fb", 29.449032) * tracks[:, 4])
        self.variance = sigma**2
        # Cover the image with overlapping spatial kernels, not disjoint assignments.
        centers = np.mgrid[0:640:side, 0:400:side].reshape(2, -1).T + side / 2
        w = np.exp(
            -0.5 * (norm(centers[:, None] - tracks[None, :, :2]) / (0.5 * side)) ** 2
        )
        total = w.sum(1)
        self.weight = total / (3 + total)
        self.w = w / np.maximum(total[:, None], 1e-300)
        self.time = float(a["dt"])

    def likelihood(self, x):
        # The variable x is the sensor displacement (old minus new in target axes).
        p = np.einsum("ijk,k->ij", self.A, x - self.arm)
        r = p - self.b
        u = self.k[:, None] * p
        v = self.variance
        h = v + np.sum(u * u, 1)
        g = (r - u * (np.sum(r * u, 1) / h)[:, None]) / v
        d2 = np.sum(r * g, 1)
        L = (1 + d2 / 4) ** -3 / (2 * np.pi * np.sqrt(v * h))
        # Includes derivative of both the quadratic form and the log determinant.
        dl = (
            -g * (6 / (4 + d2) * (1 - self.k * np.sum(g * u, 1)))[:, None]
            - u * (self.k / h)[:, None]
        )
        return L, np.einsum("nij,ni->nj", self.A, dl)

    def energy(self, x, h0=None, scale=0.25, form="regional"):
        L, dl = self.likelihood(x)
        bg = 0.1 / 6400
        if form == "regional":
            area = bg + 0.9 * np.einsum("ri,i->r", self.w, L)
            cost = -np.sum(self.weight * np.log(area))
            resp = 0.9 * L * np.einsum("r,ri->i", self.weight / area, self.w)
        elif form == "product":
            # Equalise the total power to isolate summing inside vs outside the log.
            z = bg + 0.9 * L
            w = np.einsum("r,ri->i", self.weight, self.w)
            cost = -np.sum(w * np.log(z))
            resp = w * 0.9 * L / z
        elif form == "points":
            z = bg + 0.9 * L
            w = self.weight.sum() / len(L)
            cost = -w * np.log(z).sum()
            resp = w * 0.9 * L / z
        else:
            raise ValueError(form)
        grad = -np.einsum("i,ij->j", resp, dl)
        if h0 is not None:
            q = x - h0
            s2 = (scale * self.time) ** 2
            cost += 3.5 * np.log1p(q @ q / (4 * s2))
            grad += 7 * q / (4 * s2 + q @ q)
        return cost, grad

    def solve(self, starts, h0=None, scale=0.25, form="regional"):
        def cost(u):
            e, g = self.energy(u * 0.1, h0, scale, form)
            return e, 0.1 * g

        solutions = []
        for start in starts:
            r = minimize(
                cost,
                start * 10,
                jac=True,
                method="L-BFGS-B",
                options=dict(ftol=1.0e-12, gtol=1.0e-7, maxiter=150),
            )
            if not r.success and norm(r.jac) > 0.001:
                raise RuntimeError(r.message)
            solutions.append((r.fun, r.x * 0.1))
        return sorted(solutions, key=lambda z: z[0])
