from motion_bias import integrate, Rotation
from scipy.spatial.transform import Slerp
import numpy as np


def camera(a, bridge=True):
    t = a["time"]
    g = a["gt"]
    tk = g[
        g[:, 0].searchsorted(t[0], side="right") - 1 : g[:, 0].searchsorted(t[-1]) + 1
    ]
    knots = tk[:, 0]
    alltimes = np.unique(np.r_[knots, t])
    rr = Rotation.from_quat(tk[:, 4:])
    if bridge:
        imu = integrate(alltimes, a["stamps"], a["rates"], interpolation="linear")
        anchor = rr * imu[np.searchsorted(alltimes, knots)].inv()
        rot = Slerp(knots, anchor)(alltimes) * imu
        body = rot[alltimes.searchsorted(t)]
    else:
        body = Slerp(knots, rr)(t)
    pos = np.column_stack([np.interp(t, g[:, 0], c) for c in g[:, 1:4].T])
    return body * Rotation.from_matrix(a["T"][:3, :3]), pos + body.apply(a["T"][:3, 3])
