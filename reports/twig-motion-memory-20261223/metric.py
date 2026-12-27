import numpy as np
from proposals import norm


def aligned(p, g):
    x = p - p.mean(0)
    y = g - g.mean(0)
    u, _, vt = np.linalg.svd(np.einsum("ni,nj->ij", x, y))
    r = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    return np.einsum("ni,ij->nj", x, r) + g.mean(0)


def metrics(a, gt, v):
    start = np.flatnonzero(np.isfinite(a["dv"][:, 0]))[0]
    end = np.flatnonzero(np.isfinite(gt[:, 0]))[-1]
    sel = slice(start, end)
    d = a["dt"][sel]
    z = v[sel] * d[:, None]
    assert np.isfinite(z).all()
    p = np.vstack([np.zeros(3), np.cumsum(z, axis=0)])
    g = gt[start : end + 1]
    err = abs(norm(z) - norm(np.diff(g, axis=0)))
    # Consecutive, disjoint ~1s chords. The last partial interval is excluded.
    t = np.r_[0, np.cumsum(d)]
    j = t.searchsorted(np.arange(0, t[-1], 1.0))
    distances = lambda x: norm(np.diff(x[j], axis=0))
    e, r = distances(p), distances(g)
    return dict(
        n=end - start,
        mae_mm=err.mean() * 1000,
        gross=int(sum(err > 0.05)),
        scale_pct=(e.sum() / r.sum() - 1) * 100,
        chord_mae_cm=abs(e - r).mean() * 100,
        ape_m=np.mean(norm(aligned(p, g) - g) ** 2) ** 0.5,
    )
