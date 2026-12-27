from winter import norm, save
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


def analyze(n, bridge=True, inner=False):
    a = np.load("inputs/" + n + ".npz")
    assert a["offset"] == 1.5
    R, p = camera(a, bridge)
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
    rho = pts[:, 3]
    side = (x < 185) | (x > 470)
    zones = {
        "road": (y >= 245) & (abs(x - 330) < (0.24 if inner else 0.38) * (y - 195)),
        "trees": side & (y >= 50) & (y < 200),
        "low": side & (y >= 245),
    }
    rays = np.c_[(pts[:, 1:3] - pp) / f, np.ones(len(pts))]
    stats = []
    for age in (1, 3, 5, 8):
        t = np.minimum(s + age, len(p) - 1)
        v = target[:, age]
        q = (R[t].inv() * R[s]).apply(rays)
        h = R[t].inv().apply(p[s] - p[t])

        def project(r):
            return r[:, :2] / np.maximum(0.001, r[:, 2:]) * f + pp

        r = q + h * rho[:, None]
        pred = project(r)
        view = (r[:, 2] > 0.1) & (pred > 9).all(1) & (pred < [631, 391]).all(1)
        e = norm(pred - v)
        line = np.cross(q, h)
        normal = line[:, :2] / f
        cross = abs(((v - pp) * normal).sum(1) + line[:, 2]) / np.maximum(
            1e-10, norm(normal)
        )
        # Conditional on fixed attitude and known source depth, absolute pixel sensitivity to scale.
        sens = norm(pred - project(q)) * q[:, 2] / np.maximum(0.001, r[:, 2])
        for kind, born in [("all", np.ones(len(s), bool)), ("main", pts[:, 4] == 1)]:
            for label, region in zones.items():
                points = region & (s + age < len(p)) & born
                valid = points & (rho > 0)
                usable = valid & view
                obs = usable & np.isfinite(e)
                if obs.sum() == 0:
                    continue
                rows = dict(
                    clip=n,
                    rotation="bridge" if bridge else "slerp",
                    inner=int(inner),
                    kind=kind,
                    zone=label,
                    age=age,
                    points=points.sum(),
                    stereo=valid.sum(),
                    in_frame=usable.sum(),
                    observed=obs.sum(),
                    survived=obs.sum() / usable.sum(),
                    stay=usable.sum() / valid.sum(),
                    cross_med=np.median(cross[obs]),
                    cross_over2=(cross[obs] > 2).mean(),
                    reproj_med=np.median(e[obs]),
                    reproj_over2=(e[obs] > 2).mean(),
                    sensitivity=np.median(sens[obs]),
                    depth=np.median(1 / rho[obs]),
                )
                stats.append(rows)
    return stats


if __name__ == "__main__":
    rows = [
        row
        for n in ("straight", "bend")
        for b, m in [(True, False), (False, False), (True, True)]
        for row in analyze(n, b, m)
    ]
    save("tree", rows)
    for r in rows:
        if (
            r["rotation"] == "bridge"
            and not r["inner"]
            and r["age"] in [1, 3, 5]
            and r["kind"] == "all"
        ):
            print(
                r["clip"],
                r["zone"],
                r["age"],
                *(round(float(x), 3) for x in list(r.values())[6:]),
            )
