from evaluate import *


def test_projection():
    z = batch(load("straight"), 3)
    pred, J, z0 = project(z["q"], z["t"], z["d"], z["K"], z["fb"])
    ok = z0 > 0.2

    def p(delta):
        return project(z["q"], z["t"], z["d"] + delta, z["K"], z["fb"])[0]

    np.testing.assert_allclose(
        (p(1e-5) - p(-1e-5))[ok] / 2e-5, J[ok], rtol=1.0e-6, atol=2.0e-8
    )
    np.testing.assert_allclose(line_error(z, z["q"], z["t"], pred)[ok], 0, atol=1e-7)


def test_repeat_geometry():
    a = load("bend")
    z = batch(a, 3)
    ds = []
    for j in (1, 2, 3):
        R, t = compose(a, z["b"], j)
        qz = np.einsum("ni,ni->n", R[:, 2], rays(z["u"], z["K"]))
        ds.append(z["d"] / (qz + t[:, 2] * z["d"] / z["fb"]))
    d = repeated(a, z, np.column_stack(ds))
    ok = np.isfinite(d)
    np.testing.assert_allclose(d[ok], z["d"][ok], atol=1e-10)


def test_no_future():
    a = load("bend")
    z = batch(a, 1)
    orig = estimate(z)
    for k in ("xy", "direct", "repeat"):
        a[k][:, 2:] = 1.0e3
    for k, v in estimate(batch(a, 1)).items():
        np.testing.assert_array_equal(v, orig[k])


def test_missing():
    a = batch(load("straight"), 3)
    x = estimate(a, False, False)
    y = estimate(dict(a, rep=a["rep"] * np.nan, direct=a["direct"] * np.nan))
    for k in x:
        np.testing.assert_allclose(x[k], y[k])
    assert np.all((x["pD"] >= x["both"]) & (x["pT"] >= x["both"]))
    assert np.all(x["pD"] + x["pT"] - x["both"] <= 1.0000001)


def test_neighbor_exclusion():
    u = np.array([[0, 0], [1, 1], [9, 9], [10, 10]], float)
    b = np.array([0, 0, 1, 1])
    v = np.ones_like(u) * 4
    np.testing.assert_allclose(neighbors(u, b, v), 0)
    assert np.min(neighbors(u, b * 0, v)) > 0


def test_paired():
    for scene in CLIPS:
        z = batch(load(scene), 3)
        for suffix in ["", "_small"]:
            alt = load(scene + "_inject" + suffix)
            v = alt["valid"]
            a = estimate(dict(z, d=z["d"] + alt["shift"]), spatial=False)
            b = estimate(dict(z, y=alt["y"]), spatial=False)
            np.testing.assert_allclose(a["e"][v], b["e"][v], atol=1e-8)
