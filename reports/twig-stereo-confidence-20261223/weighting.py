import numpy as np


def scale(q, mode):
    w = q * q / (q * q + 64.0)
    if mode == "reverse":
        return 1.0 - w
    if mode == "quarter":
        return np.full_like(q, 0.25)
    if mode in ("snr", "shuffle"):
        return w
    raise ValueError(mode)


def configure(g, mode, k):
    if mode in ("base", "early_stereo", "native"):
        return mode
    rng = np.random.default_rng(20261223 + k)
    g.birth_scale = scale(g.rho / g.sd, mode)
    td = g.stereo
    idx = (g.age <= 3) & (td["precision"] > 0)
    w = scale(td["rho"][idx] * np.sqrt(td["precision"][idx]), mode)
    if mode == "shuffle":
        rng.shuffle(g.birth_scale)
        rng.shuffle(w)
    td["precision"][idx] *= w
    return "base"
