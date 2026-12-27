from winter import fit
from motion_bias import integrate, Rotation
import numpy as np

z = np.load("../twig-tracker-roles-20261223/data/m3ed.npz")
for n in ("straight", "bend"):
    a = np.load("inputs/" + n + ".npz")
    t = a["time"]
    p = z["live"]
    idx = abs(p[:, 0, None] - t[None, :]).argmin(0)
    assert abs(t - p[idx, 0]).max() < 1.0e-6
    R = integrate(t, a["stamps"], a["rates"]) * Rotation.from_matrix(a["T"][:3, :3])
    pos = np.zeros((len(t), 3))
    rows = z["obs"]
    for i, k in enumerate(idx[:-1]):
        block = k // 2
        assert z["keys"][block] == block * 2
        o = rows[slice(*z["cuts"][block : block + 2])]
        selected = o[(o[:, 0] == k % 2) & (o[:, 1] == k % 2 + 1), 2:].astype(float)
        assert len(selected) > 10
        delta = fit(selected, a["K"], (R[i + 1].inv() * R[i]).as_matrix())
        pos[i + 1] = pos[i] - R[i + 1].apply(delta)
    np.savez_compressed("inputs/" + n + "_poses", live=p[idx], klt=pos, rot=R.as_quat())
