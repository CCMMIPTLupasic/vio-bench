import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from .conditional import combine
from .shared_hook import Integrator


def test_forward_mixing():
    rng = np.random.default_rng(20261215)
    p, q = (
        np.column_stack(
            [
                np.arange(100),
                rng.normal(size=(100, 3)),
                Rotation.random(100, random_state=i).as_quat(),
            ]
        )
        for i in [31, 82]
    )
    model = Integrator()
    out = np.stack([model.push(a, b) for a, b in zip(p, q)])
    np.testing.assert_allclose(out, combine(p, q, "body"), rtol=0, atol=2e-13)
    np.testing.assert_array_equal(out[:, 4:], p[:, 4:])
    with pytest.raises(ValueError):
        model.push(p[-1], q[-1])
    with pytest.raises(ValueError):
        model.push(p[50], q[51])


def test_updated_attitude_applies_to_step_being_emitted():
    a = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    b = a.copy()
    b[0] = 1.0
    b[1] = 1.0
    c = a.copy()
    c[0] = 1.0
    c[4:] = Rotation.from_euler("z", 90, degrees=True).as_quat()
    out = Integrator("end")
    out.push(a, a)
    np.testing.assert_allclose(out.push(c, b)[1:4], [0.0, 1.0, 0.0], atol=1.0e-12)
    with pytest.raises(ValueError):
        Integrator("invalid")
