import numpy as np
from repeat import factor, estimate, NAMES


def scene():
    rng = np.random.default_rng(42)
    q = np.c_[rng.uniform(-0.45, 0.45, (200, 2)), np.ones(200)]
    d = rng.uniform(4.0, 15.0, 200)
    y = q + d[:, None] * [0.002, -0.001, -0.017]
    a = y[:, 2]
    return q, y / a[:, None], d, a


def test_ratio():
    q, v, d, a = scene()
    h, ok = factor(q, v)
    assert ok.sum() > 160
    np.testing.assert_allclose(h[ok], a[ok], atol=1.0e-10)
    r, good = factor(v, q)
    np.testing.assert_allclose(r[good], 1 / a[good], atol=1.0e-10)


def test_rotation_only():
    q, v, d, a = scene()
    _, ok = factor(q, q)
    assert not ok.any()


def run(shift, scale=1.0):
    q, v, d, a = scene()
    h, ok = factor(q, v)
    u = np.c_[q[:, :2], v[:, :2]] * 380 + [320, 200, 320, 200]
    return estimate(
        np.zeros(len(d), int),
        np.ones(len(d), int),
        u,
        np.arange(len(d)),
        scale * d + shift,
        scale * d / a + shift,
        h,
        ok,
    )


def test_scale_ambiguity():
    for scale in [0.7, 1.0, 1.4]:
        np.testing.assert_allclose(run(0.0, scale), 0.0, atol=1.0e-9)


def test_sign():
    b = run(0.5)
    assert -0.5 < np.mean(b[:, NAMES.index("constant")]) < -0.3
    np.testing.assert_allclose(b, -run(-0.5), atol=1.0e-9)


def test_no_stereo():
    a = np.ones(10)
    out = estimate(
        a.astype(int),
        a.astype(int),
        np.zeros((10, 4)),
        np.arange(10),
        a,
        0 * a,
        a,
        a > 0,
    )
    assert not out.any()
