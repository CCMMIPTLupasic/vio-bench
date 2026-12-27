"""Offline diagnostic with pose reference. Test fixed depth on a later frame."""

import numpy as np
from tree import camera
from winter import norm, save


def test(n, bridge=True):
    a = np.load("inputs/" + n + ".npz")
    rot, p = camera(a, bridge)
    K = a["K"]
    pp = K[:2, 2]
    f = np.diag(K)[:2]
    pts = a["points"]
    o = a["obs"]
    s = pts[:, 0].astype(int)
    ix, t = o[:, :2].astype(int).T
    target = np.full((len(pts), 31, 2), np.nan)
    target[ix, t - s[ix]] = o[:, 2:4]
    x, y = pts[:, 1:3].T
    road = (y >= 245) & (abs(x - 330) < 0.38 * (y - 195))
    out = []
    for age in [5, 8]:
        ids = np.flatnonzero(road & (pts[:, 3] > 0) & np.isfinite(target[:, age, 0]))
        i = s[ids]
        v = target[ids]
        rho = pts[ids, 3]
        rays = np.c_[(pts[ids, 1:3] - pp) / f, np.ones(len(ids))]

        def pair(k):
            return (rot[i + k].inv() * rot[i]).apply(rays), rot[i + k].inv().apply(
                p[i] - p[i + k]
            )

        def pred(k, d):
            q, h = pair(k)
            r = q + h * d[:, None]
            return r[:, :2] / np.maximum(0.001, r[:, 2:]) * f + pp

        num = den = 0.0
        for k in (1, 2, 3):
            q, h = pair(k)
            A = h[:, :2] * f - h[:, 2:] * (v[:, k] - pp)
            b = q[:, 2:] * (v[:, k] - pp) - q[:, :2] * f
            num = num + np.sum(A * b, axis=1)
            den = den + np.sum(A * A, axis=1)
        d = num / np.maximum(den, 1.0e-10)
        ok = (d > 0.025) & (d < 1.0)
        st = norm(pred(age, rho) - v[:, age])
        tr = norm(pred(age, d) - v[:, age])
        for kind, born in [
            ("all", np.ones(len(ids), bool)),
            ("main", pts[ids, 4] == 1),
        ]:
            use = born & ok
            out.append(
                dict(
                    clip=n,
                    kind=kind,
                    bridge=int(bridge),
                    age=age,
                    survivors=born.sum(),
                    usable=use.sum(),
                    stereo=np.median(st[use]),
                    early=np.median(tr[use]),
                    wins=(tr[use] < st[use]).mean(),
                    over2_st=(st[use] > 2).mean(),
                    over2_early=(tr[use] > 2).mean(),
                    delta_px=np.median((d - rho)[use]) * float(a["fxB"]),
                )
            )
    return out


if __name__ == "__main__":
    save(
        "forecast",
        [r for n in ("straight", "bend") for b in (True, False) for r in test(n, b)],
    )
