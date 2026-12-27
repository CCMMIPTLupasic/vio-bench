from pathlib import Path
import sys, csv
import numpy as np
from scipy.optimize import least_squares
from scipy.linalg import null_space

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full import ev, EXT, Rotation, auxiliary, robust, integrate

HERE = Path(__file__).parent.resolve()


def save(name, rows):
    with open(HERE / (name + ".csv"), "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def source():
    file = HERE / "inputs/twig.npz"
    if not file.exists():
        with np.load(EXT / "observer/data/m3ed.npz") as a:
            np.savez_compressed(file, **{k: a[k] for k in ["live", "gt", "lever", "T"]})
    return dict(np.load(file))


def basis(n, bins):
    edges = np.linspace(0, n, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    B = np.stack(
        [np.interp(np.arange(n) + 0.5, centers, row) for row in np.eye(bins)], 1
    )
    np.testing.assert_allclose(B.sum(1), 1)
    return edges, centers, B


def corrected(path, fac):
    step = np.diff(path[:, 1:4], axis=0)
    out = path.copy()
    assert np.min(fac) > 0
    out[1:, 1:4] = path[0, 1:4] + np.cumsum(step * fac[:, None], axis=0)
    np.testing.assert_allclose(
        ev.norm(np.diff(out[:, 1:4], axis=0)).sum(),
        ev.norm(step).sum(),
        atol=1.0e-8,
        rtol=0.0,
    )
    return out


def multiplier(path, B, est, strength=1.0):
    length = ev.norm(np.diff(path[:, 1:4], axis=0))
    field = B.dot(est)
    return 1 + strength * (field / np.average(field, weights=length) - 1)


def gt_interp(a):
    t = a["live"][:, 0]
    g = a["gt"]
    return np.stack([np.interp(t, g[:, 0], v) for v in g[:, 1:4].T], 1)


def assess(a, fac, mode):
    p = corrected(a["live"], fac)
    r = ev.score(a, p)
    count, val = ev.independent(a, p)
    assert count == r["paired"] == 993
    np.testing.assert_allclose(val, r["ape"], atol=1e-7)
    gt = gt_interp(a)
    err = ev.align(p[:, 1:4], gt) - gt
    r["interpolated"] = ev.rms(err)
    for h in [17, 83]:
        v = gt[h:] - gt[:-h]
        ok = ev.norm(v) > 0.5
        u = v[ok] / ev.norm(v[ok])[:, None]
        e = (err[h:] - err[:-h])[ok]
        r["interp_along" + str(h)] = np.sqrt(np.mean(np.sum(e * u, axis=1) ** 2))
    return dict(mode=mode, min_scale=np.min(fac), max_scale=np.max(fac), **r)


def oracle(a, B, interpolated=False):
    p = a["live"]
    assert np.all(a["lever"] == 0)
    j, i = ev.pairs(p[:, 0], a["gt"])
    gt = gt_interp(a)[j] if interpolated else a["gt"][i, 1:4]
    step = np.diff(p[:, 1:4], axis=0)
    length = ev.norm(step)
    # Force the length-weighted mean of the linear combination to zero.
    C = B.dot(null_space(length[None].dot(B)))

    def residual(w):
        pos = np.cumsum(np.vstack([p[:1, 1:4], step * (1 + C.dot(w))[:, None]]), 0)[j]
        return (ev.align(pos, gt) - gt).ravel()

    res = least_squares(residual, np.zeros(C.shape[1]), ftol=1e-12, xtol=1e-12)
    assert res.success
    return 1 + C.dot(res.x)


if __name__ == "__main__":
    a = source()
    p = a["live"]
    rows = [assess(a, np.ones(len(p) - 1), "base")]
    for bins in [4, 6, 12, 24, 48]:
        _, _, B = basis(len(p) - 1, bins)
        for interp in (False, True):
            fac = oracle(a, B, interp)
            rows.append(
                assess(a, fac, "fit_" + str(bins) + ("_interp" if interp else ""))
            )
    save("oracle", rows)
