"""Find spatially supported 3D translation modes from one metric track transition.

The preliminary camera rotation comes from the same raw visual PnP seed.
A second motion may explain a coherent foreground or an attached shadow.
Neither semantic labels, image masks, ground truth nor gyro data enter this fit.
"""

import numpy as np

if __package__:
    from .short_window import initial_pose, metric_points
else:
    from short_window import initial_pose, metric_points


def screen_weights(uv, width, height):
    cell = np.clip(np.floor(uv / [width, height] * 4).astype(int), 0, 3)
    ids = cell[:, 0] + 4 * cell[:, 1]
    count = np.bincount(ids, minlength=16)
    weights = 1.0 / count[ids]
    return weights * (len(ids) / weights.sum())


def fit_groups(pair, K, width, height):
    seed, valid = initial_pose(pair, K)
    n = len(pair.rho)
    if n < 12 or not valid:
        return np.ones(n), seed, False
    X = metric_points(pair, K) @ seed[:3, :3].T
    if np.any(X[:, 2] <= 0.01):
        return np.ones(n), seed, False
    uv = pair.target
    focal = np.diag(K)[:2]
    xy = (uv - K[:2, 2]) / focal
    # Perspective ray constraints are linear in translation at fixed rotation.
    A = np.zeros((n, 2, 3))
    A[:, 0, 0], A[:, 1, 1] = 1.0, 1.0
    A[:, :, 2] = -xy
    A *= focal[None, :, None] / X[:, 2, None, None]
    b = (xy * X[:, 2, None] - X[:, :2]) * focal / X[:, 2, None]
    H = A.transpose(0, 2, 1) @ A
    h = np.einsum("nji,nj->ni", A, b)
    ids = np.random.default_rng(1408).integers(0, n, (48, 4))
    sampled = H[ids].sum(axis=1)
    damp = 1e-8 * (1.0 + np.trace(sampled, axis1=1, axis2=2))
    t = np.linalg.solve(
        sampled + damp[:, None, None] * np.eye(3), h[ids].sum(axis=1)[:, :, None]
    )[:, :, 0]
    proposals = np.vstack((seed[:3, 3], np.zeros(3), t))
    proposals = proposals[
        np.isfinite(proposals).all(1) & ((X[:, 2].min() + proposals[:, 2]) > 0.01)
    ]
    if not len(proposals):
        return np.ones(n), seed, False
    weights = screen_weights(pair.source, width, height)
    variance = 2.0  # one nominal pixel per endpoint
    uniform = 1.0 / (width * height)

    def density(translations):
        Y = X[None] + translations[:, None]
        e = (Y[:, :, :2] / Y[:, :, 2, None] * focal + K[:2, 2]) - uv
        sq = np.sum(e**2, axis=2) / variance
        return (1.0 + sq / 4.0) ** (-3) / (2 * np.pi * variance)

    candidate = density(proposals)
    first = np.argmax(
        np.sum(np.log(0.95 * candidate + 0.05 * uniform) * weights, axis=1)
    )
    score = np.log(0.475 * candidate + 0.475 * candidate[first] + 0.05 * uniform)
    second = np.argmax(np.sum(score * weights, axis=1))

    def refine(initial):
        T = initial.copy()
        prior = np.r_[np.full(len(T), 0.95 / len(T)), 0.05]
        for _ in range(5):
            components = np.column_stack((density(T).T, np.full(n, uniform)))
            mixture = components @ prior
            resp = components * prior / mixture[:, None]
            mass = weights @ resp
            prior = (mass + 1.0) / (mass.sum() + len(mass))
            for k, t0 in enumerate(T):
                Y = X + t0
                error = Y[:, :2] / Y[:, 2, None] * focal + K[:2, 2] - uv
                D = np.zeros((n, 2, 3))
                D[:, 0, 0], D[:, 1, 1] = focal[0], focal[1]
                D[:, :, 2] = -focal * Y[:, :2] / Y[:, 2, None]
                D /= Y[:, 2, None, None]
                sq = np.sum(error**2, axis=1) / variance
                w = weights * resp[:, k] * 6.0 / (4.0 + sq) / variance
                G = np.einsum("n,nji,njk->ik", w, D, D)
                rhs = -np.einsum("n,nji,nj->i", w, D, error)
                dt = np.linalg.solve(G + 1e-7 * (1.0 + np.trace(G)) * np.eye(3), rhs)
                before = np.log(density(t0[None])[0]) @ (weights * resp[:, k])
                for step in (1.0, 0.5, 0.25):
                    test = t0 + step * dt
                    if (
                        X[:, 2].min() + test[2] > 0.01
                        and np.log(density(test[None])[0]) @ (weights * resp[:, k])
                        >= before
                    ):
                        T[k] = test
                        break
        components = np.column_stack((density(T).T, np.full(n, uniform)))
        mixture = components @ prior
        return (
            T,
            components * prior / mixture[:, None],
            float(weights @ np.log(mixture)),
        )

    t1, r1, l1 = refine(proposals[[first]])
    t2, r2, l2 = refine(proposals[[first, second]])
    # Additional translation and mixture weight cost four degrees of freedom.
    split = 2 * (l2 - l1) > 4 * np.log(n)
    if split:
        index = int(np.argmax(weights @ r2[:, :2]))
        translation, membership = t2[index], r2[:, index]
    else:
        translation, membership = t1[0], r1[:, 0]
    T = seed.copy()
    T[:3, 3] = translation
    return membership, T, bool(split)
