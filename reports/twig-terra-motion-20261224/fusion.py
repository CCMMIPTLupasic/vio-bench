"""Causal fusion of spatial matches. Poses are camera-to-world."""

import numpy as np


def combine(bank, rot, times, history=True, uniform=False):
    # Residuals are in previous camera coordinates, velocity in the next one.
    out = []
    velocity = None
    for b, R, dt in zip(bank, rot, np.diff(times)):
        v = b[:, :3]
        score = b[:, 3]
        logits = score.copy()
        if history and velocity is not None:
            e = np.sum((v / dt - velocity) ** 2, axis=1)
            logits -= 3 * np.log1p(e / (3 * 0.20**2))
        w = np.exp(logits - logits.max())
        w /= w.sum()
        delta = np.einsum("i,ij->j", w, v)
        diff = v - delta
        # Between-mode spread, measurement floor and limited spatial support.
        sd = 0.012 + 0.025 * np.linalg.norm(delta)
        C = np.einsum("n,ni,nj->ij", w, diff, diff) + np.eye(3) * sd**2
        support = score.max() / (score.max() + 4.0)
        if uniform:
            C = np.eye(3) * 0.035**2
            support = float(score.max() > 0.0)
        out.append(
            np.r_[delta, (np.linalg.inv(np.linalg.cholesky(C)) * support).ravel()]
        )
        if score.max() > 0.0:
            target = delta / dt
            if velocity is not None:
                trust = support / (1.0 + np.trace(C) / (0.12**2))
                target = velocity + trust * (target - velocity)
            velocity = R.T @ target
        else:
            velocity = None
    return np.array(out)


def as_length(obs):
    d = np.linalg.norm(obs[:, :3], axis=1)
    w = []
    for row, t in zip(obs, d):
        L = row[3:].reshape(3, 3)
        if t == 0 or not L.any():
            w.append(0.0)
        else:
            w.append(1 / np.linalg.norm(np.linalg.solve(L.T, row[:3] / t)))
    return np.c_[d, w]


def vector_factor(p, R, L, obs):
    # Native CPU graph left increments expressed in the world frame.
    from long_graph import skew

    d = np.diff(p, axis=0)
    B = R[:-1].transpose(0, 2, 1)
    W = obs[:, 3:].reshape(-1, 3, 3)
    r = np.einsum("nij,nj->ni", W, np.einsum("nij,nj->ni", B, d) - obs[:, :3])
    s = (r * r).sum(1) / 9
    # Pseudo-Huber: bounded influence while keeping a pull from a poor initial pose.
    cost = 9 * np.sum(np.sqrt(1 + s) - 1)
    w = (1 + s) ** -0.25
    A = (W @ B) * w[:, None, None]
    J = np.zeros((len(d), 3, len(p), 6))
    i = np.arange(len(d))
    J[i, :, i, :3] = -A
    J[i, :, i + 1, :3] = A
    J[i, :, i, 3:] = A @ skew(d) @ L[:-1]
    return (
        cost,
        (r * w[:, None]).ravel(),
        np.pad(J[:, :, 1:].reshape(3 * len(d), -1), ((0, 0), (0, 3))),
    )


def smooth(bank, rot, times):
    # Constant-velocity prediction with an uncertain prior. Incorporate several modes,
    # including a no-match hypothesis to cross gaps in the depth map.
    out = []
    vel = np.zeros(3)
    cov = np.eye(3) * 1.5**2
    for b, R, dt in zip(bank, rot, np.diff(times)):
        P = cov + np.eye(3) * (0.5 * dt) ** 2
        v = b[:, :3] / dt
        S = P + np.eye(3) * (0.022 / dt) ** 2
        diff = v - vel
        e = np.einsum("ni,ij,nj->n", diff, np.linalg.inv(S), diff)
        scores = b[:, 3]
        logits = scores - scores.max() - 3 * np.log1p(e / 3.0)
        valid = scores.max() / (scores.max() + 4.0)
        w = valid * np.exp(logits)
        weights = np.r_[w, 0.035]
        weights /= weights.sum()
        gain = P @ np.linalg.inv(S)
        mu = np.vstack((vel + np.einsum("ij,nj->ni", gain, diff), vel))
        vel = np.einsum("i,ij->j", weights, mu)
        u = mu - vel
        cov = P - (1 - weights[-1]) * gain @ P + np.einsum("i,ij,ik->jk", weights, u, u)
        W = np.linalg.inv(np.linalg.cholesky(cov * dt**2 + np.eye(3) * 0.008**2))
        out.append(np.r_[vel * dt, W.ravel()])
        vel = R.T @ vel
        cov = R.T @ cov @ R
    return np.array(out)
