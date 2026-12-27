import numpy as np
from factors import point_forms, qvalue, compress, truncate, models
from pipeline import load, pair, fb
from soft import Evidence
from experiment import data
from proposals import norm


def case():
    n = "summer"
    i = 310
    a = load(n)
    aux, h, C, props = data(n)
    e = Evidence(
        dict(
            short=pair(a, i),
            K=a["K"],
            R=a["R"][i],
            lever=a["lever"],
            dt=a["dt"][i],
            fb=fb(n),
        ),
        source="short",
    )
    p = props[i]
    starts = np.vstack(
        [-a["dt"][i] * C[i + 1].T @ h[i], p[np.isfinite(p[:, 0])], np.zeros(3)]
    )
    return e, starts


def test_whitening_at_reference():
    e, s = case()
    Q, c = point_forms(e, s[0])
    L, _ = e.likelihood(s[0])
    np.testing.assert_allclose(
        c * (1 + qvalue(Q, s[:1])[0] / 4) ** -3, 0.9 * L, rtol=1.0e-9
    )


def test_truncation_and_rhs():
    r = np.random.default_rng(42)
    A = r.normal(size=(6, 10, 3))
    x = np.array([0.1, -0.2, 0.3])
    J = np.concatenate([A, -(A @ x)[:, :, None]], axis=-1)
    Q = np.einsum("nki,nkj->nij", J, J)
    F = truncate(Q)
    np.testing.assert_allclose(qvalue(F, x[None]), 0, atol=1.0e-11)
    assert np.all(np.linalg.matrix_rank(F[:, :3, :3]) == 2)
    assert np.linalg.eigvalsh(F).min() > -1.0e-10
    assert np.linalg.eigvalsh(Q - F).min() > -1.0e-10


def test_compression():
    e, s = case()
    Q, c = point_forms(e, s[0])
    prob = np.ones((1, len(c)))
    F, m = compress(Q, c, prob, e.w)
    np.testing.assert_allclose(
        qvalue(F, s) * m[None],
        np.einsum("ri,si->sr", e.w, qvalue(Q, s) * c[None]),
        rtol=1.0e-8,
    )


def test_equal_influence():
    e, s = case()
    mm = dict(models(e, s, np.random.default_rng(42)))
    for m in mm.values():
        np.testing.assert_allclose(m.power.sum(), e.weight.sum())
    for name in ["regional", "permuted"]:
        m = mm[name]
        np.testing.assert_allclose(m.W.sum(1), 1.0)
        np.testing.assert_allclose(
            np.einsum("i,ij->j", m.power, m.W), mm["density"].power
        )


def test_solvers():
    e, s = case()
    for name, m in models(e, s, np.random.default_rng(7)):

        def score(t):
            return m.score(t)[0] + 3.5 * np.log1p(
                norm(t - s[0]) ** 2 / (4 * (e.time * 0.25) ** 2)
            )

        best, one = m.solve(s, s[0], e.time)
        assert score(best[None])[0] <= score(s).min() + 1e-8, name
        assert score(one[None])[0] <= score(s)[0] + 1e-8, name


def test_blend_endpoints():
    for n in ("winter", "summer", "m3ed"):
        r = np.load("cache/" + n + "_results.npz")
        b = np.load("cache/" + n + "_blend.npz")
        for k, t in [
            ("uniform_0", "pooled"),
            ("uniform_1", "regional"),
            ("density_1", "regional"),
        ]:
            np.testing.assert_allclose(b[k], r[t], atol=1e-8, rtol=1e-8)
