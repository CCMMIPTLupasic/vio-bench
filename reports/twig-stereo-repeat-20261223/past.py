import numpy as np
from repeat import estimate, geometry, Rotation, integrate
from backwards import inputs
from concurrent.futures import ProcessPoolExecutor
from cache import ROUTES


def build(n, limit=None):
    z, t, o, s = inputs(n)
    fb = float(z["fb"]) if n != "m3ed" else float(np.load("data/stereo.npz")["fb"])
    b = np.load("backward/" + n + ".npz")
    ix = b["ix"]
    tgt = b["target"].astype(int)
    dt = b["d"].astype(float)
    xy = b["xy"].astype(float)
    if limit is not None:
        count, end = limit
        t = t[:count]
        o = o[:end]
        s = s[:end]
        mask = ix < end
        ix = ix[mask]
        tgt = tgt[mask]
        dt = dt[mask]
        xy = xy[mask]
    hist = np.zeros((len(o), 5))
    index = np.argsort(s, kind="stable")
    lo = np.flatnonzero(t >= z["stamps"][0])[0]
    hi = np.flatnonzero(t <= z["stamps"][-1] + 0.04)[-1] + 1
    R = integrate(t[lo:hi], z["stamps"], z["rates"]) * Rotation.from_matrix(
        z["T"][:3, :3]
    )
    start = s[ix]
    assert (
        (np.diff(start) >= 0).all() and (start > tgt).all() and (start - tgt <= 8).all()
    )
    for k in range(lo + 1, hi):
        l, r = start.searchsorted([k, k + 1])
        v = ix[l:r]
        if len(v) < 10:
            continue
        origin = index[np.searchsorted(s[index], k) : np.searchsorted(s[index], k + 1)]
        coords, rev = np.unique(o[origin, 2:4], axis=0, return_inverse=True)
        pix = o[v, 2:4]
        uv = np.c_[pix, xy[l:r]]
        a = start[l:r] - lo
        j = tgt[l:r] - lo
        # A boundary frame also seeds the NEXT packet. Only use seeds already
        # present when the frame closes the previous packet (2 -> 1).
        ii = np.searchsorted(origin, v)
        assert np.all(origin[ii] == v)
        known = np.ones(len(coords), bool)
        if k % 2 == 0:
            known[:] = False
            known[rev[o[origin, 0] == 2]] = True
        mask = known[rev[ii]] & (j >= 0)
        if mask.sum() < 10:
            continue
        ii = ii[mask]
        v = v[mask]
        a = a[mask]
        j = j[mask]
        uv = uv[mask]
        alpha, ok = geometry(a, j, uv, z["K"], R)
        out = estimate(
            a, j, uv, v, o[v, 6].astype(float) * fb, dt[l:r][mask], alpha, ok
        )
        p = np.zeros((len(coords), 5))
        p[rev[ii]] = out
        hist[origin] = p[rev]
    if limit is not None:
        return hist
    np.save("offsets/" + n + "-past", hist)
    print(n, np.mean(abs(hist), axis=0), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(build, ROUTES[:4]))
