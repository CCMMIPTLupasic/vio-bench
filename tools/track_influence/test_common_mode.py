import numpy as np
import pytest

from .common_mode import rotate_pair, solve_shared


def test_low_rank():
    g = np.random.default_rng(16)
    n = g.normal(size=(90, 2))
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    rhs = g.normal(size=(len(n), 3))
    for rho in [0.0, 0.01, 0.5, 0.98]:
        V = (1 - rho) * np.eye(len(n)) + rho * np.einsum("ij,kj->ik", n, n)
        ref = np.linalg.solve(V, rhs)
        np.testing.assert_allclose(solve_shared(n, rhs, rho), ref, atol=1.0e-10)
    with pytest.raises(ValueError):
        solve_shared(n, rhs, 1.0)


def test_axis_sign_and_lengths():
    x = np.array([[1.0, 0.05, 0.0], [0.9, -0.05, 0.0]])
    for sign in (-1, 1):
        a, ok = rotate_pair(x, [1.0, 0.0, 0.0], np.array([10.0, 1.0, 0.0]) * sign)
        assert ok
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), np.linalg.norm(a, axis=1))
        np.testing.assert_allclose(
            a.sum(0), np.array([10.0, 1.0, 0.0]) * 1.9 / np.sqrt(101)
        )
        assert not np.shares_memory(a, x)


def test_reject_short_and_orthogonal():
    x = np.ones((2, 3))
    for a, b in [
        ([0.09, 0, 0], [1, 0, 0]),
        ([1, 0, 0], [0, 1, 0]),
        ([1, 0, 0], [0, 0, 0]),
    ]:
        y, ok = rotate_pair(x, a, b)
        assert not ok
        np.testing.assert_array_equal(x, y)
