import numpy as np
from scipy.stats import multivariate_normal
from tools.native_joint.likelihood import frame, C, precision, prepare
from fit import fit, training


def test_density_gradient():
    e = np.array([[0.4, 0.8], [2.0, -3.0], [0, 7.0]])
    p = np.array([0.02, 0.08, 0.2])

    def loss(x):
        return -np.log(
            (1 - p) * multivariate_normal.pdf(x, mean=np.zeros(2), cov=np.eye(2))
            + p * multivariate_normal.pdf(x, mean=np.zeros(2), cov=C * C * np.eye(2))
        )

    diff = np.column_stack(
        [(loss(e + d) - loss(e - d)) / (2.0e-6) for d in 1.0e-6 * np.eye(2)]
    )
    np.testing.assert_allclose(precision(e, p)[:, None] * e, diff, atol=1.0e-8)


def test_rotation_and_jacobian():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(8, 2))
    a[0] = 0
    f = frame(a)
    np.testing.assert_allclose(
        f @ f.transpose(0, 2, 1), np.tile(np.eye(2), (8, 1, 1)), atol=1.0e-12
    )
    z = np.zeros((8, 13))
    r = rng.normal(size=(8, 2))
    h = rng.normal(size=(8, 2, 10))
    d = rng.normal(size=10)
    model = ("global", np.array([[1.5, 0.4, 0.02]]))
    y, j, p = prepare(model, z, a, r, h)
    np.testing.assert_allclose(y + j @ d, prepare(model, z, a, r + h @ d, h)[0])


def test_fit():
    rng = np.random.default_rng(999)
    x = rng.normal(size=(50000, 2)) * [1.4, 0.65]
    x[rng.random(len(x)) < 0.08] *= C
    np.testing.assert_allclose(fit(x, "global"), [1.4, 0.65, 0.08], rtol=0.05)


def test_folds():
    for k in ["klt-ponds", "klt-long"]:
        assert not set(training(k)) & {"klt-ponds", "klt-long"}
    assert not set(training("m3ed")) & {"klt-m3ed", "m3ed"}
