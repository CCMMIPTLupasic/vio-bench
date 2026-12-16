import numpy as np
import pytest

from .rectified_offset import M3ED_OVC, RectifiedOffset


def params():
    return {
        "intrinsics": {"fx": 50.0, "fy": 50.0, "cx": 2.0, "cy": 0.0},
        "noise": {
            "noise_model": "disparity",
            "stereo_fb": 10.0,
            "z_min": 1.0,
            "z_max": 20.0,
        },
    }


def test_range_missing_and_immutable():
    c = RectifiedOffset((1, 5), (50.0, 50.0, 2.0, 0.0), 10.0, 1.5)
    rho = np.array([[0.4, 0.8, 0.9, 0.2, np.nan]], dtype=np.float32)
    w = np.array([[1.0, 2.0, 1.0, 0.0, 1.0]], dtype=np.float32)
    old = rho.copy()
    x, p = c.apply(rho, w, **params())
    np.testing.assert_array_equal(rho, old)
    np.testing.assert_allclose(x, [[0.55, 0.95, 0.0, 0.0, 0.0]])
    np.testing.assert_array_equal(p, [[1.0, 2.0, 0.0, 0.0, 0.0]])
    assert x.dtype == rho.dtype and p.dtype == w.dtype


def test_reject_wrong_camera_rgbd_and_double_correction():
    c = RectifiedOffset((1, 5), (50.0, 50.0, 2.0, 0.0), 10.0, 1.5)
    a = np.ones(c.shape)
    with pytest.raises(ValueError):
        c.apply(a, a, already_corrected=True, **params())
    for k, v in [("noise_model", "linear"), ("stereo_fb", 20.0)]:
        b = params()
        b["noise"][k] = v
        with pytest.raises(ValueError):
            c.apply(a, a, **b)
    with pytest.raises(ValueError):
        M3ED_OVC.apply(a, a, **params())


def test_calibrated_shift_equals_historical_formula():
    c = M3ED_OVC
    rng = np.random.default_rng(42)
    prior = rng.uniform(0.04, 3.0, size=c.shape).astype("float32")
    weights = rng.uniform(0.0, 2.0, size=c.shape).astype("float32")
    weights[::2] = 0
    values = c.apply(
        prior,
        weights,
        intrinsics=dict(zip(("fx", "fy", "cx", "cy"), c.intrinsics)),
        noise={
            "noise_model": "disparity",
            "stereo_fb": c.fb,
            "z_min": 0.3,
            "z_max": c.fb / 2,
        },
    )
    expected = np.where(weights > 0, prior.astype(float) + 1.5 / c.fb, 0.0).astype(
        "float32"
    )
    np.testing.assert_array_equal(values[0], expected)
    np.testing.assert_array_equal(values[1], weights)
