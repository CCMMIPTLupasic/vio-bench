import numpy as np
import pytest
from depth import load, contrast, evaluate, ROUTES
from aggregate import joint, stream
from pool import pool


def sample(b, k):
    d = np.tile(np.arange(4.0, 12.0), 12)
    h = 0.02 * d
    x = np.repeat([100.0, 250.0, 550.0], 32)
    y = np.tile(np.repeat([100.0, 300.0], 16), 3)
    return contrast(
        np.zeros(len(d), int), h, k * d + b, d, x, y, np.zeros(len(d)), 1, True, h / d
    )


@pytest.mark.parametrize("bias", [-0.25, 0.0, 0.25])
@pytest.mark.parametrize("k", [0.97, 1.0, 1.03])
def test_shift_scale_separation(bias, k):
    result = sample(bias, k)
    np.testing.assert_allclose(result[0, :2], [bias, 0.02 / k], atol=1.0e-10)


def test_degenerate():
    v = np.ones((25, 4, 5, 6))
    assert np.isnan(joint(v)).all()
    assert np.all(stream(v)[:25] == 0)


def test_joint():
    v = np.zeros((25, 4, 5, 6))
    z = np.linspace(0.15, 1.3, 25)[:, None, None]
    v[:, :, :, 5] = z
    v[:, :, :, 0] = -0.18 - z * 0.29
    np.testing.assert_allclose(joint(v), [-0.18, 0.29], atol=1.0e-10)


@pytest.mark.parametrize("n", ROUTES)
def test_truncated(n):
    v = np.load("votes/" + n + ".npz")["clean"]
    imu = np.load("logs/" + n + "-ref.npy")
    b = np.load("logs/" + n + "-pool.npy")
    for size in (len(v) // 3, 2 * len(v) // 3):
        part = evaluate(load(n, size), "clean")
        np.testing.assert_allclose(part, v[:size], rtol=0, atol=1.0e-8, equal_nan=True)
        _, small = pool(part, imu[:size])
        np.testing.assert_allclose(small, b[:size], rtol=0, atol=1.0e-8)
        altered = part.copy()
        altered[-1] = np.nan
        np.testing.assert_allclose(
            pool(altered, imu[:size])[1], small, rtol=0, atol=1e-8
        )
