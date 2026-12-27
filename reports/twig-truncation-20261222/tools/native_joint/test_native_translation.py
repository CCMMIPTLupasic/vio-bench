import numpy as np
from tools.native_joint.native_translation import NativeTranslation, projected_change


def test_change_preserves_perpendicular_component_and_never_overshoots():
    full, selected = np.array([3., 0, 0]), np.array([5., 0, 0])
    for native_x, expected in [(2., 2.), (3., 2.), (4.5, .5), (5., 0.), (7., 0.)]:
        native = np.array([native_x, 9., 7.])
        np.testing.assert_array_equal(projected_change(native, full, selected), [expected, 0, 0])


def test_single_motion_preserves_native_clock_positions_and_quaternions(monkeypatch):
    from tools.native_joint import native_translation as mod
    native = np.array([[t, t*t, 0, 1, 0, 0, 0, 1] for t in (0., .1, .2, .3)])
    refiner = NativeTranslation(native, np.eye(4))
    monkeypatch.setattr(mod, "fit_groups", lambda *args: (np.ones(20), None, False))
    for a,b in [(-.1, 0.), (0., .1), (.1, .2)]:
        refiner.observe(a,b,None,np.eye(3),16,16)
    np.testing.assert_array_equal(native, refiner.trajectory())
    assert refiner.splits == 0 and len(refiner.times) == 3
