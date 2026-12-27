import numpy as np
from soft import Evidence
import pytest


@pytest.mark.parametrize("form", ["points", "product", "regional"])
def test_gradient(form):
    e = Evidence(dict(np.load("inputs/winter_805_10.npz")))
    h = np.array([0.01, 0.04, -0.11])
    for x in [
        np.zeros(3),
        np.array([0.003, 0.045, -0.145]),
        np.array([-0.002, 0.02, -0.08]),
    ]:
        fun = lambda y: e.energy(y, h, form=form)
        eps = 1.0e-7
        numeric = np.array(
            [(fun(x + eps * u)[0] - fun(x - eps * u)[0]) / (2 * eps) for u in np.eye(3)]
        )
        np.testing.assert_allclose(numeric, fun(x)[1], rtol=1.0e-6, atol=2.0e-5)


def test_order():
    a = dict(np.load("inputs/winter_805_10.npz"))
    x = np.array([0.003, 0.045, -0.145])
    z = Evidence(a).energy(x)
    a.update(ct=a["ct"][::-1], short=a["short"][::-1])
    v = Evidence(a).energy(x)
    for k in (0, 1):
        np.testing.assert_allclose(z[k], v[k], rtol=1.0e-9)


def test_compromise():
    K = np.diag([200.0, 200.0, 1.0])
    xy = np.array([[80.0, 80.0], [80.0, 240.0], [480.0, 80.0], [480.0, 240.0]])

    def tracks(sign):
        return np.c_[xy, xy + [sign * 0.2, 0], np.full(4, 0.25)]

    a = dict(
        ct=tracks(1), short=tracks(-1), K=K, lever=np.zeros(3), dt=0.1, R=np.eye(3)
    )
    e = Evidence(a, sd=0.0)
    best = e.solve([np.array([0.01, 0, 0])])[0][1]
    # Observed target bearings in A differ slightly between the two shifts.
    # Require an interior stationary point with a lower cost than either endpoint.
    assert -0.004 < best[0] < 0.004
    for direction in [-1, 1]:
        assert e.energy(best)[0] < e.energy(np.array([direction * 0.004, 0., 0.]))[0]
    assert np.linalg.norm(e.energy(best)[1]) < 1.e-4
