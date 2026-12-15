"""Local translation experiments. These are not a full TWIG trajectory replay.

Rotation is frozen at a visual PnP proposal. GT is absent from every fit and
selection function. Removal tests retain that same rotation for all variants.
"""

import numpy as np


def project_jacobian(X, t, K):
    Y = X + t
    if np.any(Y[:, 2] <= .01):
        raise ValueError("Point behind camera")
    f = np.diag(K)[:2]
    xy = Y[:, :2]/Y[:, 2, None]
    prediction = xy*f + K[:2, 2]
    J = np.zeros((len(X), 2, 3))
    J[:, 0, 0], J[:, 1, 1] = f
    J[:, :, 2] = -xy*f
    J /= Y[:, 2, None, None]
    return prediction, J


def translation_fit(X, uv, K, initial, weights=None, max_steps=20):
    a = np.ones(len(X)) if weights is None else np.asarray(weights, float)
    if (len(X) < 6 or a.shape != (len(X),) or not np.isfinite(a).all()
            or np.any(a < 0) or (a > 0).sum() < 6):
        raise ValueError("At least six finite positively weighted tracks required")
    t = np.asarray(initial, float).copy()

    def linearize(t):
        p, J = project_jacobian(X, t, K)
        r = p-uv
        s = np.sum(r*r, axis=1)/2.
        cost = float(np.sum(a*3.*np.log1p(s/4.)))
        w = a*3./(4.+s)
        H = np.einsum("n,nji,njk->ik", w, J, J)
        grad_i = np.einsum("n,nji,nj->ni", w, J, r)
        return cost, H, grad_i

    for _ in range(max_steps):
        cost, H, rows = linearize(t)
        step = np.linalg.solve(H+np.eye(3)*1.e-9*(1+np.trace(H)), -rows.sum(0))
        if np.linalg.norm(step) < 1.e-9:
            break
        accepted = False
        for alpha in (1., .5, .25, .125, .0625):
            candidate = t+alpha*step
            try:
                after = linearize(candidate)[0]
            except ValueError:
                continue
            if after <= cost:
                t = candidate
                accepted = True
                break
        if not accepted:
            break
    cost, H, rows = linearize(t)
    # First-order displacement after removing one factor, not a probability
    # that removing that point improves physical trajectory accuracy.
    influence = np.linalg.solve(H+np.eye(3)*1.e-9*(1+np.trace(H)), rows.T).T
    return t, influence, cost


def sensor_displacement(R, t, lever_in_camera):
    r = np.asarray(lever_in_camera)
    return float(np.linalg.norm(R.T @ (r-t)-r))


def epipolar_error(source, target, F):
    a = np.column_stack((source, np.ones(len(source))))
    b = np.column_stack((target, np.ones(len(target))))
    line = a @ F.T
    norm = np.linalg.norm(line[:, :2], axis=1)
    valid = norm > 1.e-12
    distance = np.full(len(a), np.nan)
    distance[valid] = np.abs(np.sum(line[valid]*b[valid], axis=1))/norm[valid]
    return distance
