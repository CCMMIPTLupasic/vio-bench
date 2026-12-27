import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ape_metric import align, rms
from long_graph import norm


def score(a, g, x):
    gt = a["gt"]
    ref = np.column_stack([np.interp(g.time, gt[:, 0], p) for p in gt[:, 1:4].T])
    body = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:]))(g.time)
    ref += body.apply(a["T"][:3, 3])
    p, angles, d = g.unpack(x)
    error = align(p, ref) - ref
    r = norm(ref[17:] - ref[:-17])
    s = norm(p[17:] - p[:-17])
    ok = r > 0.5
    return dict(
        ape=rms(error),
        p95=np.percentile(norm(error), 95),
        scale2=np.sqrt(np.mean((s[ok] / r[ok] - 1) ** 2)) * 100,
        signed2=100 * (sum(s[ok]) / sum(r[ok]) - 1),
        rpe=rms(error[17:] - error[:-17]),
    )
