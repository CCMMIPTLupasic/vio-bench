"""Prefix-only depth and motion evidence. Inputs contain no reference fields."""

import numpy as np
from motion_bias import integrate, Rotation
from scipy.spatial import cKDTree


def norm(x):
    return np.linalg.norm(x, axis=-1)


def motion(a):
    t = a["time"]
    K = a["K"]
    f = K[0, 0]
    c = K[:2, 2]
    C = (
        integrate(t, a["stamps"], a["rates"]) * Rotation.from_matrix(a["T"][:3, :3])
    ).as_matrix()
    R = C[1:].transpose(0, 2, 1) @ C[:-1]
    T = np.full((len(R), 3), np.nan)
    for i, r in enumerate(R):
        o = a["short"][a["cuts"][i] : a["cuts"][i + 1]].astype(float)
        if len(o) < 12:
            continue
        q = np.c_[(o[:, :2] - c) / f, np.ones(len(o))] @ r.T
        v = o[:, 2:4] - c
        A = np.empty((len(o), 2, 3))
        A[:, :, :2] = np.eye(2) * f
        A[:, :, 2] = -v
        A *= o[:, 4, None, None]
        y = v * q[:, 2:] - q[:, :2] * f
        x = np.zeros(3)
        for _ in range(12):
            w = 1 / (1 + (norm(A @ x - y) / 1.5) ** 2)
            x = np.linalg.solve(
                np.einsum("nij,nik,n->jk", A, A, w) + 1e-10 * np.eye(3),
                np.einsum("nij,ni,n->j", A, y, w),
            )
        T[i] = x
    return R, T


def project(q, h, d, f):
    v = q + h * d[:, None, None]
    return v[:, :, :2] / np.maximum(0.05, v[:, :, 2:]) * f


def triangulate(q, h, y, f):
    A = h[:, :, :2] * f - y * h[:, :, 2:]
    b = q[:, :, 2:] * y - q[:, :, :2] * f
    return np.sum(A * b, axis=(1, 2)) / np.maximum(np.sum(A * A, axis=(1, 2)), 1e-10)


def plane(delta, d):
    if len(d) < 5:
        return np.nan
    A = np.c_[np.ones(len(d)), delta / 40]
    if np.linalg.cond(A) > 25:
        return np.nan
    base = 1 / (1 + (norm(delta) / 40) ** 2)
    w = base
    for _ in range(5):
        x = np.linalg.solve((A.T * w) @ A + np.eye(3) * 1e-10, (A.T * w) @ d)
        w = base / (1 + ((A @ x - d) / 0.5) ** 2)
    return x[0] if x[0] > 0.5 else np.nan


def neighbors(p, ids, stereo, early):
    # Source frame only, extra tracks only, no target disparity in selection.
    vals = np.full((len(ids), 2), np.nan)
    count = np.zeros(len(ids), int)
    for b in np.unique(p[ids, 0]):
        i = np.flatnonzero(p[ids, 0] == b)
        js = np.flatnonzero((p[:, 0] == b) & (p[:, 4] == 0) & (stereo > 0))
        if len(js) < 5:
            continue
        dist, j = cKDTree(p[js, 1:3]).query(
            p[ids[i], 1:3], k=18, distance_upper_bound=60
        )
        for z, r in enumerate(i):
            take = js[j[z, (dist[z] >= 8) & (dist[z] < 60)]]
            if len(take) < 5:
                continue
            u = ids[r]
            diff = p[take, 1:3] - p[u, 1:3]
            count[r] = len(take)
            vals[r, 0] = plane(diff, stereo[take])
            good = (early[take] > 0.5) & (early[take] < 65)
            vals[r, 1] = plane(diff[good], early[take[good]])
    return vals, count


def transport(d, qz, hz):
    den = 1.0 - d * hz
    return np.where((d > 0) & (den > 0.05), d * qz / np.maximum(0.05, den), np.nan)


def mean_valid(x):
    count = np.isfinite(x).sum(1)
    return np.where(count > 0, np.nansum(x, 1) / np.maximum(count, 1), np.nan)


def setup(a, age, rt=None):
    R, T = motion(a) if rt is None else rt
    p = a["points"]
    o = a["obs"]
    f = a["K"][0, 0]
    fb = float(a["fxB"])
    c = a["K"][:2, 2]
    s = p[:, 0].astype(int)
    uv = np.full((len(s), age, 2), np.nan)
    D = np.zeros((len(s), age))
    ix, t = o[:, :2].astype(int).T
    j = t - s[ix] - 1
    use = (j >= 0) & (j < age)
    uv[ix[use], j[use]] = o[use, 2:4] - c
    D[ix[use], j[use]] = a["repeat"][use]
    q = np.c_[(p[:, 1:3] - c) / f, np.ones(len(s))]
    h = np.zeros_like(q)
    qs = []
    hs = []
    for j in range(age):
        k = np.minimum(s + j, len(T) - 1)
        q = np.einsum("ijk,ik->ij", R[k], q)
        h = np.einsum("ijk,ik->ij", R[k], h) + T[k] / fb
        qs.append(q)
        hs.append(h)
    q = np.stack(qs, 1)
    h = np.stack(hs, 1)
    d = p[:, 3] * fb
    early = triangulate(q[:, :2], h[:, :2], uv[:, :2], f)
    ids = np.flatnonzero(
        (p[:, 4] == 1)
        & (d > 0.5)
        & (s + age < len(R) + 1)
        & np.isfinite(uv).all((1, 2))
        & np.isfinite(h).all((1, 2))
        & ((q[:, :, 2] + h[:, :, 2] * d[:, None]) > 0.15).all(1)
    )
    planes, count = neighbors(p, ids, d, early)
    q, h, uv, D, d = q[ids], h[ids], uv[ids], D[ids], d[ids]
    rep = transport(D, q[:, :, 2], h[:, :, 2])
    return dict(
        ids=ids,
        q=q,
        h=h,
        y=uv,
        f=f,
        d=d,
        plane=planes[:, 0],
        short=planes[:, 1],
        count=count,
        rep=mean_valid(rep),
        reps=rep,
        D=D,
    )


def estimates(b):
    q, h, d, y, f = [b[k] for k in ("q", "h", "d", "y", "f")]
    own = triangulate(q, h, y, f)
    # Disparity prior 0.5 px, per-observation image scale 1 px.
    A = h[:, :, :2] * f - y * h[:, :, 2:]
    den = (A * A).sum((1, 2))

    def valid(v):
        return np.where(np.isfinite(v) & (v > 0.5), v, d)

    surface = b["plane"]
    early = b["short"]
    rep = b["rep"]
    n = np.isfinite(b["reps"]).sum(1)
    avg = valid((d + np.nansum(b["reps"], 1)) / (1 + n))
    local = valid((d + surface) / 2)
    fused = valid((4 * d + den * own) / (4 + den))
    # Limit influence of extreme repeat errors. Median includes the birth measurement.
    robust = np.nanmedian(np.c_[d, b["reps"]], axis=1)
    same = np.isfinite(surface) & (abs(rep - surface) <= 1)
    safe = np.where(same, robust, d)
    return dict(
        stereo=d,
        own=valid(own),
        mix=fused,
        local=local,
        short=valid((d + early) / 2),
        repeat=avg,
        median=robust,
        agree=safe,
    )
