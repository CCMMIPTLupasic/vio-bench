"""One-way observations. No poses from the reference trajectory."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

NAMES = ("m3ed", "ponds", "long", "sand", "spot_easy", "spot_hard")


def norm(v):
    return np.linalg.norm(v, axis=-1)


def dot(a, b):
    return np.sum(a * b, axis=-1)


def integrate(t, stamps, rates):
    cuts = np.unique(np.r_[t, stamps[(stamps > t[0]) & (stamps < t[-1])]])
    k = stamps.searchsorted(cuts[:-1], side="right") - 1
    assert min(k) >= 0 and max(cuts[1:] - stamps[k]) < 0.05
    steps = Rotation.from_rotvec(rates[k] * np.diff(cuts)[:, None]).as_matrix()
    r = np.empty((len(cuts), 3, 3))
    r[0] = np.eye(3)
    for i, step in enumerate(steps):
        r[i + 1] = r[i] @ step
    return Rotation.from_matrix(r[cuts.searchsorted(t)])


def project(x, v, d, f, c):
    ray = x + v * d[:, None]
    z = ray[:, 2]
    xy = ray[:, :2] / np.maximum(0.05, z[:, None])
    return xy * f + c, (v[:, :2] - v[:, 2:] * xy) * f / np.maximum(0.05, z[:, None]), z


def motion(x, y, d, f, c, slot):
    # v = camera translation expressed in the target frame divided by fB.
    yy = (y - c) / f
    A = np.tile(np.eye(3)[:2], (len(x), 1, 1))
    A[:, :, 2] = -yy
    A *= d[:, None, None] * f[None, :, None]
    b = (x[:, 2:] * yy - x[:, :2]) * f
    h = np.einsum("nji,njk->nik", A, A)
    rhs = np.einsum("nji,nj->ni", A, b)
    # Five separate robust fits to disjoint complements (even the IRLS
    # scale excludes the test fold). Damping handles weak geometry.
    fold = slot % 5
    use = fold[None, :] != np.arange(5)[:, None]
    w = use.astype(float)
    for _ in range(6):
        M = np.einsum("fn,nij->fij", w, h)
        r = np.einsum("fn,ni->fi", w, rhs)
        v = np.linalg.solve(M + 1.0e-6 * np.eye(3), r[:, :, None])[:, :, 0]
        e = norm(np.einsum("nij,fj->fni", A, v) - b)
        scale = np.maximum(1.0, np.nanmedian(np.where(use, e, np.nan), axis=1))
        w = use / (1 + (e / scale[:, None]) ** 2)
    return v[fold], scale[fold], use.sum(1)[fold]


def update(d, precision, along, across, j, robust, weight=1.0):
    # Scalar linearized inverse-depth update with one pixel of nominal noise.
    q = along**2 / (1 + j * j / precision) + across**2
    w = 1 / (1 + q / 4) if robust else np.ones_like(d)
    w = w * weight
    post = precision + j * j * w
    return np.clip(d + w * j * along / post, 0.5, 140.0), post


def weight(rule, k):
    odd = np.arange(1, 8, 2, dtype=float)
    if rule == "base":
        return 1.0
    if rule == "taper":
        return 1.0 / odd[k]
    if rule == "constant":
        return (1.0 / odd).mean()
    if rule == "reverse":
        return 1.0 / odd[3 - k]
    raise ValueError(rule)


def predict(a, robust=True, rule="base"):
    s = a["source"]
    f = np.diag(a["K"])[:2]
    c = a["K"][:2, 2]
    R = integrate(a["time"], a["stamps"], a["rates"]) * Rotation.from_matrix(
        a["T"][:3, :3]
    )
    disparity = a["disparity"]
    d = disparity.copy()
    precision = np.full(len(s), 4.0)
    keep = d > 0
    history = np.zeros(len(d))
    rays = np.c_[(a["uv"] - c) / f, np.ones(len(s))]
    results = []
    for t in range(9, len(a["time"]), 2):
        for k in range(min(4, (t - 9) // 2 + 1)):
            age = 2 * k + 1
            i = t - age
            ix = np.flatnonzero(
                (s == i) & (disparity > 0) & np.isfinite(a["ct"][:, k, 0])
            )
            eligible = np.flatnonzero(s == i)
            prior = keep[ix].copy()
            keep[eligible] = False
            if len(ix) < 12:
                continue
            y = a["ct"][ix, k]
            x = (R[t].inv() * R[i]).apply(rays[ix])
            v, fit, n = motion(x, y, disparity[ix], f, c, ix)
            old = d[ix]
            pred, J, z = project(x, v, old, f, c)
            j = norm(J)
            axis = J / np.maximum(1.0e-10, j[:, None])
            along = dot(y - pred, axis)
            across = dot(y - pred, axis[:, ::-1] * [1, -1])
            after, pr = update(
                old, precision[ix], along, across, j, robust, weight(rule, k)
            )
            pred2, _, z2 = project(x, v, after, f, c)
            ok = prior & (n >= 10) & (z > 0.15) & (z2 > 0.15) & (j > 1.0e-4)
            assert np.isfinite(after).all()
            change = abs(after - old)
            cumulative = abs(after - disparity[ix])
            lk = norm(y - a["lk"][ix, k])
            rev = (
                norm(a["revision"][ix, k] - a["ct"][ix, k - 1])
                if k
                else np.full(len(ix), np.nan)
            )
            # All summary variables below are available at t.
            summary = dict(
                pid=ix,
                t=np.full(len(ix), t),
                age=np.full(len(ix), age),
                disp=disparity[ix],
                support=n,
                fit=fit,
                lever=j,
                sd=1 / np.sqrt(precision[ix]),
                pre=norm(y - pred),
                post=norm(y - pred2),
                along=abs(along),
                across=abs(across),
                previous=history[ix],
                old=old,
                after=after,
                step=change,
                shift=cumulative,
                image_step=norm(pred2 - pred),
                lk_missing=~np.isfinite(lk),
                lk=np.nan_to_num(lk),
                rev_missing=~np.isfinite(rev),
                rev=np.nan_to_num(rev),
            )
            if ok.any():
                results.append({k: v[ok] for k, v in summary.items()})
            valid = ix[ok]
            keep[valid] = True
            precision[valid] = pr[ok]
            d[valid] = after[ok]
            history[valid] = norm(y - pred)[ok]
    return {k: np.concatenate([r[k] for r in results]) for k in results[0]}


def label(a, ref, q):
    from scipy.spatial.transform import Slerp

    gt = ref["gt"]
    time = a["time"]
    body = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:]))(time)
    cam = body * Rotation.from_matrix(a["T"][:3, :3])
    pos = np.column_stack(
        [np.interp(time, gt[:, 0], col) for col in gt[:, 1:4].T]
    ) + body.apply(a["T"][:3, 3])
    f = np.diag(a["K"])[:2]
    c = a["K"][:2, 2]
    pid = q["pid"]
    i = a["source"][pid]
    j = q["t"] + 2
    assert np.all(q["age"] == j - 2 - i)
    y = a["ct"][pid, q["age"] // 2 + 1]
    x = (cam[j].inv() * cam[i]).apply(np.c_[(a["uv"][pid] - c) / f, np.ones(len(j))])
    tr = cam[j].inv().apply(pos[i] - pos[j])
    normal = np.cross(x, tr)
    width = norm(normal[:, :2] / f)
    epi = abs(dot((y - c) / f, normal[:, :2]) + normal[:, 2]) / np.maximum(
        width, 1.0e-12
    )
    valid = (norm(tr) > 0.02) & (width > 1.0e-8) & (x[:, 2] > 0.1)
    rho = ref["lidar"][pid]
    proj, _, z = project(x, tr, rho, f, c)
    inframe = (z > 0.15) & (proj > 0).all(1) & (proj < [640, 400]).all(1)
    return dict(
        visible=np.isfinite(y[:, 0]),
        valid=valid,
        epi=epi,
        refdisp=rho * a["fxB"],
        pixel=np.where(inframe, norm(proj - y), np.nan),
    )


def generate(n, robust=True):
    a = dict(np.load("inputs/" + n + ".npz"))
    q = predict(a, robust)
    q = {k: v[q["t"] + 2 < len(a["time"])] for k, v in q.items()}
    for value in q.values():
        assert np.isfinite(value).all()
    q.update(label(a, dict(np.load("inputs/" + n + "_ref.npz")), q))
    return q


if __name__ == "__main__":
    Path("features").mkdir(exist_ok=True)
    for n in NAMES:
        for mode, robust in [("robust", True), ("linear", False)]:
            q = generate(n, robust)
            np.savez_compressed(f"features/{n}_{mode}", **q)
            ok = q["valid"] & q["visible"]
            print(
                n,
                mode,
                len(ok),
                ok.sum(),
                (q["epi"][ok] > 2).mean(),
                np.isfinite(q["pixel"]).sum(),
                flush=True,
            )
