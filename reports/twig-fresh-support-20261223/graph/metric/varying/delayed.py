"""Finite buffers over frozen published poses. Every complete chunk preserves its path length."""

from local_scale import *


def estimate(p, T, b, ds, window):
    fac = np.ones(len(p) - 1)
    for start in range(0, len(fac), window):
        stop = min(start + window, len(fac))
        m = stop - start
        if m < 40:
            continue
        # Recompute per-ID triangulation after truncation. No tracks born outside this block.
        first, last = np.searchsorted(b["points"][:, 0], [start, stop + 1])
        o = b["obs"]
        sel = (o[:, 0] >= first) & (o[:, 0] < last) & (o[:, 1] <= stop)
        ob = o[sel].copy()
        ob[:, 0] -= first
        ob[:, 1] -= start
        pts = b["points"][first:last].copy()
        pts[:, 0] -= start
        block = dict(
            points=pts,
            obs=ob,
            time=b["time"][start : stop + 1],
            **{k: b[k] for k in ("T", "K", "fxB", "offset")},
        )
        edges, _, B = basis(m, 2)
        data = samples(p[start : stop + 1], T, block, ds[sel])
        if len(data[0]) < 20:
            continue
        fit = model(data, edges)
        if min(f["tracks"] for f in fit) < 20:
            continue
        fac[start:stop] = multiplier(
            p[start : stop + 1], B, [f["affine"] for f in fit], 0.1
        )
    return fac


def run():
    a = source()
    p = a["live"]
    T = a["T"]
    with np.load(HERE / "inputs/m3ed.npz") as raw:
        b = {k: raw[k] for k in ["obs", "points", "time", "T", "K", "fxB", "offset"]}
    ds = np.load(HERE / "inputs/stereo.npz")["d"]
    rows = []
    for window in (84, 168, 336):
        f = estimate(p, T, b, ds, window)
        rows.append(assess(a, f, "block" + str(window)))
        length = ev.norm(np.diff(p[:, 1:4], axis=0))
        for start in range(0, len(f), window):
            sl = slice(start, start + window)
            np.testing.assert_allclose(
                f[sl].dot(length[sl]), length[sl].sum(), atol=1.0e-8
            )
        # Truncation check at the second chunk boundary.
        stop = 2 * window
        prefix = estimate(p[: stop + 1], T, b, ds, window)
        np.testing.assert_allclose(prefix, f[:stop], atol=1.0e-12)
    save("delayed", rows)


if __name__ == "__main__":
    run()
