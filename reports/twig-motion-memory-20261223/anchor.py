"""Re-anchor on the last six available raw KLT winners, transported with the IMU."""

import numpy as np


def forecast(a):
    dv, base = a["dv"], a["base"]
    D = np.cumsum(np.nan_to_num(dv), axis=0)
    out = np.full_like(dv, np.nan)
    start = np.flatnonzero(np.isfinite(dv[:, 0]))[0]
    for i in range(start, len(dv)):
        s = slice(max(start - 1, i - 6), i)
        ok = np.isfinite(base[s, 0])
        if ok.any():
            out[i] = D[i] + np.median((base[s] - D[s])[ok], axis=0)
        else:
            out[i] = out[i - 1] + dv[i]
    return out
