import numpy as np
from local import free, predict, score_model
from carry import prior


def test_two_flows():
    a = np.array([[[0.0, 0.0]] * 6 + [[12.0, 5.0]] * 7])
    v, p = free(a, np.ones((1, 13)), 2)
    np.testing.assert_allclose(
        v[0, np.argsort(v[0, :, 0])], [[0, 0], [12, 5]], atol=0.02
    )
    np.testing.assert_allclose(p.sum(1), 1)


def test_no_destination():
    a = dict(np.load("inputs/winter_805_10.npz"))
    assert a["src"].shape[1] == 3
    n, out = predict({k: a[k] for k in ("src", "K", "R", "short", "t")})
    for m, (v, p) in out.items():
        np.testing.assert_allclose(p.sum(1), 1)
        assert np.isfinite(v).all()


def test_memory():
    p = np.array([[0.75, 0.25], [0.8, 0.2]])
    v = prior([1, 2], {1: np.array([0.0, 1.0])}, p, 0.5)
    np.testing.assert_allclose(v, [[0.375, 0.625], [0.8, 0.2]])


def test_score():
    x = np.array([[[0.0, 0.0], [8.0, 0.0]]])
    p = np.array([[0.7, 0.3]])
    nll, e = score_model(x[:, 1], x, p)
    assert e[0] == 8
    assert nll[0] < score_model(x[:, 1], x[:, :1], np.ones((1, 1)))[0][0]
