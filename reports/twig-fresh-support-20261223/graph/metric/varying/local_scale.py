"""Estimate local scale from tracks, assess separately against the reference."""

from evaluate import *
from scipy.stats import spearmanr


def samples(p, T, b, ds, main=False, gyro=False):
    np.testing.assert_allclose(p[:, 0], b["time"], atol=1.0e-6, rtol=0)
    np.testing.assert_allclose(T, b["T"])
    assert float(b["offset"]) == 1.5
    R = Rotation.from_quat(p[:, 4:])
    q = p[:, 1:4] + R.apply(T[:3, 3])
    cam = R * Rotation.from_matrix(T[:3, :3])
    if gyro:
        # Integrate relative rotation on each track instead of using absolute reported orientations.
        G = integrate(b["time"], b["stamps"], b["rates"]) * Rotation.from_matrix(
            T[:3, :3]
        )
        # Each step of translation is expressed in a common frame using the camera orientation at its start.
        step = (G[:-1] * cam[:-1].inv()).apply(np.diff(q, axis=0))
        q = np.vstack((np.zeros(3), step.cumsum(0)))
        cam = G
    x, y, track, end = auxiliary(b, q, cam, b["time"], ds, main)
    use = x > 4
    return (x[use], y[use], track[use], b["points"][track[use], 0], end[use])


def model(data, edges):
    x, y, id0, t, end = data
    _, b, _ = robust(x, y, id0, True)
    estimates = []
    for l, r in zip(edges, edges[1:]):
        use = (t >= l) & (t < r)
        u, v, i = x[use], y[use], id0[use]
        k, c, n = robust(u, v, i, True)
        prop = robust(u, v, i)[0]
        shared = robust(u, v - b, i)[0]
        estimates.append(dict(tracks=n, affine=k, prop=prop, shared=shared, bias=c))
    return estimates


def run():
    a = source()
    p = a["live"]
    n = len(p) - 1
    with np.load(HERE / "inputs/m3ed.npz") as raw:
        b = {k: raw[k] for k in raw.files if k not in ("gt", "timing")}
    ds = np.load(HERE / "inputs/stereo.npz")["d"]
    rows = [assess(a, np.ones(n), "base")]
    blocks = []
    controls = []
    diagnostics = []
    cache = {}
    for label, main, gyro in [
        ("aux", False, False),
        ("main", True, False),
        ("gyro", False, True),
    ]:
        data = samples(p, a["T"], b, ds, main, gyro)
        for bins in [12, 6, 24] if label == "aux" else [12]:
            edge, c, B = basis(n, bins)
            fits = model(data, edge)
            for key in ["affine", "prop", "shared"]:
                best = np.array([v[key] for v in fits])
                tag = f"{label}_{bins}_{key}"
                for w in [0.1, 1.0]:
                    fac = multiplier(p, B, best, w)
                    method = tag + ("_weak" if w == 0.1 else "_full")
                    rows.append(assess(a, fac, method))
                    if bins == 12 and w == 0.1:
                        cache[tag] = fac
                        if label == "aux":
                            for k in range(bins):
                                val = assess(
                                    a, multiplier(p, B, np.roll(best, k), w), method
                                )
                                controls.append(dict(shift=k, **val))
            # The next columns are diagnostics and not estimator inputs.
            interp = gt_interp(a)
            for k, rec in enumerate(fits):
                l, r = int(round(edge[k])), int(round(edge[k + 1]))

                def centered(x):
                    return x - x.mean(0)

                v = centered(p[l : r + 1, 1:4])
                u = centered(interp[l : r + 1])
                local_oracle = np.sum(centered(ev.align(v, u)) * u) / (v * v).sum()
                length = ev.norm(np.diff(p[l : r + 1, 1:4], axis=0)).sum()
                blocks.append(
                    dict(
                        source=label,
                        bins=bins,
                        index=k,
                        start=l,
                        finish=r,
                        distance=length,
                        ref=local_oracle,
                        **rec,
                    )
                )
    for label in ("aux", "main", "gyro"):
        section = [r for r in blocks if r["source"] == label and r["bins"] == 12]
        for key in ("affine", "prop", "shared"):
            obs, ref = [np.array([r[k] for r in section]) for k in [key, "ref"]]
            diagnostics.append(
                dict(
                    source=label,
                    method=key,
                    pearson=np.corrcoef(obs, ref)[0, 1],
                    rank=spearmanr(obs, ref).statistic,
                )
            )
    save("blocks", blocks)
    save("results", rows)
    save("shifts", controls)
    save("correlation", diagnostics)
    np.savez("fields.npz", **cache)


if __name__ == "__main__":
    run()
