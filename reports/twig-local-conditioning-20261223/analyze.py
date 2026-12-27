"""Geometry diagnostic. Run after the motion memory experiment, without GT."""

import sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh

root = Path(__file__).resolve().parent.parent / "twig-motion-memory-20261223"
sys.path.insert(0, str(root))
from pipeline import NAMES, pair, fb, save
from soft import Evidence
from impulse import inertial


def groups(xy, ids):
    # Recursively bisect along the larger image extent into equal-size leaves.
    if len(ids) == 8:
        return [ids]
    u = xy[ids]
    axis = np.ptp(u, axis=0).argmax()
    m = len(ids) // 16 * 8
    ordered = ids[np.argsort(u[:, axis], kind="stable")]
    return groups(xy, ordered[:m]) + groups(xy, ordered[m:])


def paired(o, A, rng, K):
    ids = rng.permutation(len(o))[: len(o) // 8 * 8]
    local = np.array(groups(o[:, :2], ids))
    wide = ids.reshape(-1, 8)
    np.testing.assert_array_equal(np.sort(local.ravel()), np.sort(wide.ravel()))
    out = {}
    for name, I in [("local", local), ("shuffled", wide)]:
        xy = o[I, :2]
        rms = np.sqrt(
            np.mean(np.sum((xy - xy.mean(1, keepdims=True)) ** 2, axis=2), axis=1)
        )
        J = A[I].reshape(len(I), 16, 3)
        _, s, Vt = np.linalg.svd(J, full_matrices=False)
        if name == "local":
            uv = (o[I, 2:4] - K[:2, 2]) / np.diag(K)[:2]
            ray = np.c_[uv.mean(1), np.ones(len(I))]
            ray /= np.linalg.norm(ray, axis=1)[:, None]
            cosine = np.abs(np.sum(ray * Vt[:, -1], axis=1))
            out["weak_angle_deg"] = np.median(
                np.degrees(np.arccos(np.clip(cosine, 0, 1)))
            )
        out[name + "_px"] = np.median(rms)
        out[name + "_cond"] = np.median(s[:, 0] / s[:, -1])
        out[name + "_weak_mm"] = np.median(1000 / s[:, -1])
        out[name + "_mid_mm"] = np.median(1000 / s[:, 1])
    return out


def blocks(e, x):
    # Projected IRLS geometry: freeze depth scale, Student weights and posterior at x.
    p = np.einsum("nik,k->ni", e.A, x - e.arm)
    u = p * e.k[:, None]
    S = np.eye(2) + u[:, :, None] * u[:, None, :]
    inv = np.linalg.inv(S)
    err = p - e.b
    d2 = np.einsum("ni,nij,nj->n", err, inv, err)
    L, _ = e.likelihood(x)
    w = 0.9 * e.w * L[None, :]
    w = e.weight[:, None] * w / (0.1 / 6400 + w.sum(1, keepdims=True))
    w *= 6 / (4 + d2)
    G = np.einsum("nki,nkl,nlj->nij", e.A, inv, e.A)
    H = np.einsum("rn,nij->rij", w, G)
    return H, w, G


def spectrum(H):
    lam, U = np.linalg.eigh(H)
    assert np.min(lam) > -1e-8
    v = U[:, :, 0]
    full = H.sum(0)
    cut = full - np.einsum("i,ij,ik->jk", lam[:, 0], v, v)
    # Minimum fraction retained over ALL nonzero common directions.
    frac = eigvalsh(cut, full)[0]
    assert -1e-8 <= frac <= 1 + 1e-8
    return np.sqrt(np.linalg.cond(full)), frac


def run(name):
    a = dict(np.load(root / "inputs" / f"{name}.npz"))
    z = dict(np.load(root / "inputs" / f"{name}_imu.npz"))
    C, _ = inertial(z)
    v = np.load(root / "cache" / f"{name}_modes.npz")["v"][:, 0]
    rng = np.random.default_rng(20261223)
    rows = []
    for i in np.flatnonzero(np.isfinite(v[:, 0])):
        o = pair(a, i)
        e = Evidence(
            dict(
                short=o,
                K=a["K"],
                R=a["R"][i],
                lever=a["lever"],
                dt=a["dt"][i],
                fb=fb(name),
            ),
            source="short",
        )
        x = -C[i + 1].T @ v[i] * a["dt"][i]
        H, w, G = blocks(e, x)
        np.testing.assert_allclose(
            H.sum(0), np.einsum("n,nij->ij", w.sum(0), G), rtol=1.0e-10, atol=1.0e-8
        )
        cond, frac = spectrum(H)
        # Compare pre-mixture geometry, no responsibility or Student shrinkage.
        raw = np.einsum("rn,nki,nkj->rij", e.w * e.weight[:, None], e.A, e.A)
        _, rawfrac = spectrum(raw)
        rows.append(
            dict(
                scene=name,
                i=i,
                **paired(o, e.A, rng, a["K"]),
                global_cond=cond,
                retained=frac,
                retained_raw=rawfrac,
            )
        )
    return rows


if __name__ == "__main__":
    rows = []
    summary = []
    for n in NAMES:
        r = run(n)
        rows.extend(r)
        s = dict(scene=n, frames=len(r))
        for key in list(r[0])[2:]:
            a = np.array([item[key] for item in r])
            s[key] = np.median(a)
            if "retained" in key:
                s[key + "_p10"] = np.percentile(a, 10)
        print(n, {k: round(float(y), 4) for k, y in list(s.items())[1:]}, flush=True)
        summary.append(s)
    save("frames", rows)
    save("summary", summary)
