import numpy as np
from tools.native_joint.hierarchy import (
    design,
    eliminate,
    conditional_precision,
    parameters,
)
from tools.native_joint.likelihood import precision
from variance import profile


def test_full_precision():
    rng = np.random.default_rng(128)
    X = rng.normal(size=(28, 11))
    Z = rng.normal(size=(28, 7))
    w = rng.uniform(0.2, 2, size=len(Z))
    S, M = eliminate(X, Z, w)
    cov = np.diag(1 / w) + np.einsum("ik,jk->ij", Z, Z)
    P = np.linalg.solve(cov, X)
    np.testing.assert_allclose(S, np.einsum("ni,nj->ij", X, P), atol=1.0e-10)
    np.testing.assert_allclose(M, np.einsum("ni,nj->ij", Z, P), atol=1.0e-10)


def test_independent():
    rng = np.random.default_rng(71)
    e = rng.normal(size=(30, 2)) * 3
    pi = rng.uniform(0.01, 0.25, size=len(e))
    np.testing.assert_allclose(
        conditional_precision(e, pi, np.ones(2)),
        np.repeat(precision(e, pi)[:, None], 2, axis=1),
        atol=1.0e-10,
    )


def test_no_cross_pair():
    o = np.array(
        [
            [0, 1, 30, 30, 35, 35],
            [1, 0, 35, 35, 30, 30],
            [1, 2, 30, 30, 35, 35],
            [0, 1, 120, 120, 126, 126],
        ]
    )
    z = design(o)
    np.testing.assert_array_equal(z[0], z[1])
    assert z[0] @ z[2] == 0 and z[0] @ z[3] == 1
    np.testing.assert_array_equal(
        parameters("pair_cross", np.array([[0.2, 0.3], [0.4, 0.1]])), [[0, 0], [0.4, 0]]
    )


def test_fit_two_levels():
    rng = np.random.default_rng(309)
    pair = np.repeat(np.arange(1000), 40)
    tile = np.tile(np.repeat(np.arange(5), 8), 1000)
    y = (
        np.sqrt(0.25) * rng.normal(size=1000)[pair]
        + np.sqrt(0.35) * rng.normal(size=5000)[5 * pair + tile]
        + np.sqrt(0.40) * rng.normal(size=len(tile))
    )
    np.testing.assert_allclose(profile(y, pair, tile), [0.25, 0.35], atol=0.03)
