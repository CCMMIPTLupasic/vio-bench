"""Fresh auxiliary tracks around surviving long tracks, same-frame controls."""

import csv
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

root = Path(__file__).resolve().parents[1] / "twig-field-20261223"
sys.path.insert(0, str(root))
from distribution import transverse_gt
from local import integrate

# Exclude points with strongly overlapping patches in a separate run.
inner = int(sys.argv[1]) if __name__ == "__main__" and len(sys.argv) > 1 else 0


def fit(A, b, valid):
    w = valid.astype(float)
    for _ in range(4):
        J = (A * w[:, :, None, None]).reshape(len(A), -1, 3).transpose(0, 2, 1)
        H = np.einsum("nik,nkj->nij", J, A.reshape(len(A), -1, 3))
        v = np.linalg.solve(
            H + np.eye(3) * 1e-8, np.einsum("nik,nkj->nij", J, b.reshape(len(A), -1, 1))
        )[:, :, 0]
        assert np.isfinite(v).all()
        r = np.linalg.norm(np.einsum("nkij,nj->nki", A, v) - b, axis=2)
        scatter = np.nanmedian(np.where(valid, r, np.nan), axis=1)
        w = valid / (1 + (r / np.maximum(0.5, 1.5 * scatter[:, None])) ** 2)
    return v, scatter


def clip(folder, name, seed):
    a = dict(np.load(folder / "inputs" / (name + ".npz")))
    d = dict(np.load(folder / (name + "-dist.npz")))
    P, o = a["points"], a["obs"]
    f = a["K"][0, 0]
    c = a["K"][:2, 2]
    g = integrate(a["time"], a["stamps"], a["rates"]) * Rotation.from_matrix(
        a["T"][:3, :3]
    )
    pos = np.c_[d["target_x"], d["target_y"]]
    table = np.full((len(P), 84), -1, int)
    table[d["id"], d["t"]] = np.arange(len(pos))
    j = np.where(d["age"] >= 6)[0]
    t = d["t"][j]
    s = (t - 1) // 2 * 2
    i = table[d["id"][j], s]
    good = i >= 0
    i, j, s, t = [x[good] for x in (i, j, s, t)]
    assert np.all(d["id"][i] == d["id"][j])
    old = abs(d["raw"][i])
    now = abs(d["raw"][j])
    raw = transverse_gt(a, np.c_[d["x"], d["y"]] + c, d["s"], d["t"])
    np.testing.assert_allclose(raw(pos + c), d["raw"], atol=1e-5)
    rng = np.random.default_rng(seed)
    aux = P[o[:, 0].astype(int)]
    pool = (aux[:, 4] == 0) & (aux[:, 3] > 0)
    z = np.full((len(j), 12), np.nan)
    for end in np.unique(t):
        m = np.flatnonzero(t == end)
        start = s[m[0]]
        use = np.flatnonzero(pool & (aux[:, 0] == start) & (o[:, 1] == end))
        if len(use) < 10:
            continue
        X = aux[use, 1:3] - c
        Y = o[use, 2:4] - c
        rot = g[end].inv() * g[start]
        ray = lambda x: rot.apply(np.c_[x / f, np.ones(len(x))])
        W = ray(X)
        A = np.broadcast_to(np.eye(2), (len(X), 2, 2))
        A = (
            np.concatenate([A, -Y[:, :, None] / f], axis=2)
            * f
            * aux[use, 3, None, None]
        )
        b = Y * W[:, 2:] - W[:, :2] * f
        dist = np.linalg.norm(pos[i[m], None] - X, axis=2)
        near = np.where(dist >= inner, dist, np.inf)
        k = np.minimum((near <= 60).sum(1), 16)
        keep = (k >= 5) & ((dist > 60).sum(1) >= k)
        if not keep.any():
            continue
        m, dist, k, near = m[keep], dist[keep], k[keep], near[keep]
        center = ray(pos[i[m]])
        for l, D in enumerate(
            [near, np.where(dist > 60, rng.random(dist.shape), np.inf), dist]
        ):
            idx = D.argsort(1)[:, :16]
            valid = np.arange(idx.shape[1]) < k[:, None]
            if l == 2:
                idx = np.arange(len(X))[None, :]
                valid = np.ones_like(idx, dtype=bool)
            v, scatter = fit(A[idx], b[idx], valid)
            h = v[:, :2] * center[:, 2:] - v[:, 2:] * center[:, :2]
            N = (
                h[:, ::-1]
                * [1, -1]
                / np.maximum(1e-10, np.linalg.norm(h, axis=1, keepdims=True))
            )
            e = ((pos[j[m]] - f * center[:, :2] / center[:, 2:]) * N).sum(1)
            z[m, l * 4 : l * 4 + 4] = np.c_[
                np.broadcast_to(scatter, e.shape), abs(e), e[:, None] * N
            ]

    # Independent one-shot projection. Never feed an adjusted coordinate back into KLT.
    def corrected(l):
        xy = pos.copy()
        xy[j] -= z[:, 4 * l + 2 : 4 * l + 4]
        return abs(raw(xy + c)[j])

    return np.c_[
        d["s"][j],
        t,
        old,
        now,
        z[:, 0:2],
        z[:, 4:6],
        corrected(0),
        corrected(1),
        d["gap60"][j],
        z[:, 9],
        corrected(2),
    ]


def summary(name, a):
    valid = np.isfinite(a[:, 4])
    b = a[valid]
    r = dict(
        route=name,
        total=len(a),
        supported=len(b),
        onset=int(((b[:, 2] <= 2) & (b[:, 3] > 2)).sum()),
    )
    for col, key in [(3, "raw"), (8, "near"), (9, "far"), (12, "frame")]:
        v = b[:, col]
        r[key + "_p95"] = np.percentile(v, 95)
        r[key + "_over2"] = (v > 2).mean()
    for key, high in [("quiet", False), ("noisy", True)]:
        codes = b[:, 0] * 100 + b[:, 1]
        idx = []
        for code in np.unique(codes):
            rows = np.where(codes == code)[0]
            n = len(rows) // 4
            if n < 2:
                continue
            order = rows[b[rows, 4].argsort()]
            idx.extend(order[-n:] if high else order[:n])
        r[key + "_n"] = len(idx)
        for col, variant in [(3, "raw"), (8, "near"), (12, "frame")]:
            r[key + "_" + variant] = np.mean(b[idx, col] > 2)
    # Rank within pairs sharing birth frame and current frame. The old GT error is a selection filter only.
    for cohort, mask in [("all", valid), ("matched", valid & np.isfinite(a[:, 10]))]:
        rows = a[mask & (a[:, 2] <= 2)]
        codes = rows[:, 0] * 100 + rows[:, 1]
        scores = []
        for code in np.unique(codes):
            v = rows[codes == code]
            pos = v[:, 3] > 2
            if pos.all() or not pos.any():
                continue
            delta = v[pos, None, :] - v[None, ~pos, :]
            scores.append((0.5 + 0.5 * np.sign(delta)).reshape(-1, v.shape[1]))
        r[cohort + "_pairs"] = sum(map(len, scores))
        if not scores:
            continue
        avg = np.concatenate(scores).mean(0)
        for col, key in [
            (4, "scatter"),
            (5, "near"),
            (6, "far_scatter"),
            (7, "far"),
            (10, "same_birth_gap"),
            (11, "frame"),
        ]:
            if col != 10 or cohort == "matched":
                r[cohort + "_" + key] = avg[col]
    return r


if __name__ == "__main__":
    data = {}
    for folder in sorted(root.glob("*/clips.txt")):
        for line in folder.read_text().split():
            name = line.split(":")[0]
            block = clip(folder.parent, name, sum(map(ord, name + folder.parent.name)))
            block[:, 0] += 100 * sum(map(len, data.values()))
            data.setdefault(name, []).append(block)
    assert sum(map(len, data.values())) == 34
    rows = [summary(name, np.concatenate(v)) for name, v in data.items()]
    for spot in [False, True]:
        rows.append(
            summary(
                "spot" if spot else "car",
                np.concatenate(
                    [
                        x
                        for k, v in data.items()
                        if k.startswith("spot") == spot
                        for x in v
                    ]
                ),
            )
        )
    with open(
        Path(__file__).with_name(f"annulus{inner}.csv" if inner else "summary.csv"), "w"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[-1].keys())
        writer.writeheader()
        writer.writerows(rows)
