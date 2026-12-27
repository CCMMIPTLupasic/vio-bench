import numpy as np
import pytest
from online import StereoState
from state import residual


def sample(shift=0.2):
    b = np.zeros((25, 15))
    b[:, 0] = np.arange(len(b)) * 0.24
    b[:, 1] = b[:, 0] + 0.24
    b[:, 11:14] = 1.0
    t = b[:, 0, None]
    f = np.sin(t * np.array([1.0, 2.0, 3.0]))
    b[:, 5:8] = f + [2, 3, 7] + t * [0, 0, 9.81]
    b[:, 2:5] = (1 + 0.11 * shift) * f + [5, 3, -4] + t * [0.03, 0.22, -0.3]
    return b


@pytest.mark.parametrize("shift", [-0.2, 0.0, 0.2])
def test_velocity_and_linear_drift_eliminated(shift):
    b = sample(shift)
    estimate, sd, *_ = residual(b, b, b, "inertial")
    assert estimate == pytest.approx(shift, abs=1.0e-10)
    assert np.isfinite(sd) and sd > 0


@pytest.mark.parametrize("reason", ["constant", "imu", "stereo"])
def test_no_update(reason):
    b = sample()
    if reason == "constant":
        b[:, 2:5] = [3, 5, 0]
        b[:, 5:8] = b[:, 0, None] * [0, 0, 9.81]
    elif reason == "imu":
        b[0, 13] = 0
    else:
        b[:8, 12] = 0
    s = StereoState()
    for row in b:
        s.append(row)
    assert s.mu == 0 and s.trace[0][1] == 0


def test_block_causality():
    b = sample()
    s = StereoState()
    for row in b[:-1]:
        s.append(row)
    assert s.mu == 0 and not s.trace
    s.append(b[-1])
    assert 0 < s.mu < 0.2 and s.var < 0.25**2
    old = s.mu
    for row in sample(-0.2)[:-1]:
        s.append(row)
    assert s.mu == old and len(s.trace) == 1
