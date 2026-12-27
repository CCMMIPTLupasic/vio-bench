"""Use only observations available by the first publication that consumes the packet."""

from backwards import inputs
from repeat import estimate, geometry, Rotation, integrate
import numpy as np


def calculate(t, st, rates, T, K, o, s, b, kind):
    R = integrate(t, st, rates) * Rotation.from_matrix(T[:3, :3])
    fb = float(np.load("data/stereo.npz")["fb"])
    files = ["forward"] if kind == "next" else ["m3ed", "forward"]
    records = [np.load("backward/" + key + ".npz") for key in files]
    ix, tgt, dt, xy = [
        np.concatenate([z[k] for z in records]) for k in ("ix", "target", "d", "xy")
    ]
    valid = (ix < len(o)) & (tgt < len(t))
    ix = ix[valid]
    tgt = tgt[valid]
    dt = dt[valid]
    xy = xy[valid]
    order = np.argsort(s[ix], kind="stable")
    ix = ix[order]
    tgt = tgt[order]
    dt = dt[order].astype(float)
    xy = xy[order].astype(float)
    start = s[ix]
    index = np.argsort(s, kind="stable")
    assert (abs(start - tgt) <= 8).all() and (start != tgt).all()
    hist = np.zeros((len(o), 5))
    for k in range(b):
        l, r = start.searchsorted([k, k + 1])
        v = ix[l:r]
        if len(v) < 10:
            continue
        origin = index[np.searchsorted(s[index], k) : np.searchsorted(s[index], k + 1)]
        coords, rev = np.unique(o[origin, 2:4], axis=0, return_inverse=True)
        ii = np.searchsorted(origin, v)
        assert np.all(origin[ii] == v)
        known = np.ones(len(coords), bool)
        if k % 2 == 0 and k > 0:
            known[:] = False
            known[rev[o[origin, 0] == 2]] = True
        mask = known[rev[ii]]
        if mask.sum() < 10:
            continue
        ii = ii[mask]
        v = v[mask]
        a = start[l:r][mask]
        j = tgt[l:r][mask]
        uv = np.c_[o[v, 2:4], xy[l:r][mask]]
        alpha, ok = geometry(a, j, uv, K, R)
        out = estimate(
            a, j, uv, v, o[v, 6].astype(float) * fb, dt[l:r][mask], alpha, ok
        )
        p = np.zeros((len(coords), 5))
        p[rev[ii]] = out
        hist[origin] = p[rev]
    return hist


def build(kind):
    z, t, o, s = inputs("m3ed")
    clock = z["main_head"][:, 0]
    anchor = z["main_at"]
    # Each source frame is no later than its packet endpoint. Required
    # images for each endpoint must have arrived at the first publication.
    delays = []
    for end in range(2, len(t), 2):
        i = int(anchor.searchsorted(t[end]))
        delays.append(i - end)
        assert i < len(clock) and clock[i] >= clock[end + 8]
    print("Minimum frame margin", min(delays) - 8, flush=True)
    end = z["cuts"][(z["keys"] + 2 < len(t)).sum()]
    out = calculate(
        clock, z["stamps"], z["rates"], z["T"], z["K"], o[:end], s[:end], len(t), kind
    )
    hist = np.zeros((len(o), 5))
    hist[:end] = out
    np.save("offsets/m3ed-" + kind, hist)
    print(kind, hist.mean(0), flush=True)


if __name__ == "__main__":
    for kind in ["next", "symmetric"]:
        build(kind)
