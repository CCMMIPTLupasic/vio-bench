"""Estimate additive disparity shift from parallax variation at unknown translation scale."""

import numpy as np
from repeat import factor, integrate, Rotation
from cache import ROUTES
from concurrent.futures import ProcessPoolExecutor


def slope(q, v, ds, dt):
    if len(ds) < 20:
        return np.nan
    a, good, h, sep = factor(q, v, True)
    h *= np.sign(np.median(h))
    ok = good & (h * sep > 0.008) & (sep > 0.16)
    if ok.sum() < 15:
        return np.nan
    # h = ||T|| / Z_source. Estimate the unknown metric scale as a nuisance.
    d = ds.copy()
    both = (dt > 0) & (abs(ds - a * dt) < 1.5)
    d[both] = (ds[both] + a[both] * dt[both]) * 0.5
    x = h[ok]
    y = d[ok]
    X = np.column_stack([x, np.ones(len(x))])
    coef = np.array([np.median(y / x), 0.0])
    for _ in range(5):
        e = y - X @ coef
        prec = 1 / (0.5**2 + (0.0015 * coef[0] / sep[ok]) ** 2 + (e / 1.5) ** 2)
        H = np.einsum("ij,ik,i->jk", X, X, prec)
        rhs = np.einsum("ij,i,i->j", X, y, prec)
        if np.linalg.cond(H) > 1.0e7:
            return np.nan
        coef = np.linalg.solve(H, rhs)
    if coef[0] <= 0 or np.linalg.inv(H)[1, 1] > 0.6**2:
        return np.nan
    return -coef[1]


def votes(o, dt, fb, K, R):
    def rays(x):
        return np.c_[(x - K[:2, 2]) / np.diag(K)[:2], np.ones(len(x))]

    u = rays(o[:, 2:4])
    v = rays(o[:, 4:6])
    ds = o[:, 6] * fb
    b = []
    for i, j in [(0, 1), (1, 0), (1, 2), (2, 1)]:
        ix = (o[:, 0] == i) & (o[:, 1] == j)
        q = (R[j].inv() * R[i]).apply(u[ix])
        b.append(slope(q, v[ix], ds[ix], dt[ix]))
    return b


def build(n):
    z = np.load("data/" + n + ".npz")
    o = z["obs"].astype(float)
    st = z["stamps"]
    if n == "m3ed":
        t = z["main_native"][:, 0]
        keys = z["keys"]
        cuts = z["cuts"]
        stereo = np.load("data/stereo.npz")
    else:
        t = z["init"][:, 0]
        cuts = np.r_[0, z["cut"]]
        keys = np.arange(len(cuts) - 1) * 2
        stereo = z
    fb = float(stereo["fb"])
    dt = stereo["target"]
    ok = np.flatnonzero((t >= st[0]) & (t <= st[-1] + 0.04))
    lo, hi = ok[0], ok[-1] + 1
    R = integrate(t[lo:hi], st, z["rates"]) * Rotation.from_matrix(z["T"][:3, :3])
    delta = np.load("offsets/" + n + ".npy")
    ans = []
    for k, i, j in zip(keys, cuts[:-1], cuts[1:]):
        if k < lo or k + 2 >= hi or i == j:
            continue
        row = votes(o[i:j], dt[i:j], fb, z["K"], R[k - lo : k - lo + 3])
        ans.append([t[k + 2], i, j, delta[i, -1], *row])
    obs = np.array(ans)
    np.save("offsets/" + n + "-votes", obs)
    print(
        n,
        len(obs),
        np.nanpercentile(obs[:, 4:], [10, 25, 50, 75, 90]).round(3),
        np.isfinite(obs[:, 4:]).mean().round(3),
        np.nanmedian(obs[:, 4:], axis=0).round(3),
        flush=True,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(build, ROUTES))
