import numpy as np
from scipy.special import expit


def frame(A):
    norm = np.linalg.norm(A, axis=1)
    u = A / np.maximum(norm[:, None], 1.0e-10)
    u[norm < 1.0e-10] = [1.0, 0.0]
    return np.stack((u, u[:, ::-1] * [1, -1]), axis=1)


C = 4.0


def bins(z, mode):
    if mode in ("global", "gauss"):
        return np.zeros(len(z), int)
    u, v = (0, 1) if mode == "scatter" else (3, 4)
    cross = np.searchsorted([0.2, 0.4, 0.7], z[:, u])
    along = np.searchsorted([0.4, 0.8, 1.6], z[:, v])
    return np.where(z[:, 2] > 0, 1 + 4 * cross + along, 0)


def responsibility(q, pi):
    p = np.clip(pi, 1.0e-15, 1.0 - 1.0e-15)
    return np.where(
        pi == 0, 0.0, expit(np.log(p / (1 - p)) - 2 * np.log(C) + 0.5 * (1 - C**-2) * q)
    )


def prepare(model, rows, A, r, H):
    mode, tab = model
    params = tab[bins(rows[:, 7:13], mode)]
    W = frame(A) / params[:, :2, None]
    return (
        (W @ r[:, :, None])[:, :, 0],
        W @ H,
        None if mode.startswith("relative") else params[:, 2],
    )


def load_model(model, mode):
    if not mode.startswith("relative"):
        return mode, model[mode]
    # Keep TWIG's robust kernel and change only relative residual scales.
    tab = model["width"].copy()
    tab[:, :2] /= model["global"][0, :2]
    if mode == "relative_cross":
        tab[:, 0] = 1.0
    elif mode == "relative_along":
        tab[:, 1] = 1.0
    elif mode != "relative":
        raise ValueError(mode)
    return mode, tab


def precision(e, pi):
    return 1.0 - (1.0 - C**-2) * responsibility((e * e).sum(1), pi)
