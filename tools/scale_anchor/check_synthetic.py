"""Known stereo geometry and prefix-invariance checks; run with Python."""

import numpy as np
from scipy.spatial.transform import Rotation
from joint_stereo import refine
from stereo_odometry import fixed_rotation
from anchor_replay import Anchor, rigid_rmse, replay

rng = np.random.default_rng(35)
K = np.array([[528.0, 0, 319.5], [0, 528.0, 199.5], [0, 0, 1]])
fb = 63.36
X = rng.uniform([-2, -1.5, 4], [2, 1.5, 22], (250, 3))
R = Rotation.from_rotvec([0.005, -0.015, 0.007]).as_matrix()
t = np.array([0.07, -0.01, -0.83])
Y = X @ R.T + t


def pix(X):
    return X[:, :2] / X[:, 2:] * K[0, 0] + K[:2, 2]


p, q = pix(X), pix(Y)
for true_bias in [1.5, 1.56, 1.44]:
    d0 = fb / X[:, 2] - true_bias
    d1 = fb / Y[:, 2] - true_bias
    T, n = fixed_rotation(p, q, d0, K, fb, R)
    stats = np.zeros(6)
    result, used = refine(p, q, d0, d1, K, fb, R, T, stats=stats)
    information, gradient = stats[:2]
    assert n > 150 and used > 150 and information > 0
    delta = -gradient / information
    e = np.linalg.norm(result[:3, 3] + R.T @ t)
    if true_bias == 1.5:
        assert e < 1e-7, (result, e)
    else:
        assert abs(delta - (true_bias - 1.5)) < 0.006, (true_bias, delta)
        assert np.linalg.norm(result[:3, 3] + delta * stats[2:5] + R.T @ t) < e / 4
ts = np.arange(12, dtype=float)
xyz = np.column_stack((ts, ts * 0.1, ts * 0.01))
anchors = [Anchor(0, 3, 3.3, 3), Anchor(3, 6, 3.3, 8), Anchor(6, 9, 2.9, 9)]
corr, gains, audit = replay(ts, xyz, anchors)
for n in range(2, len(ts) + 1):
    prefix, prefix_gains, _ = replay(ts[:n], xyz[:n], anchors)
    assert np.array_equal(corr[:n], prefix) and np.array_equal(
        gains[: n - 1], prefix_gains
    )
assert np.allclose(corr[:4], xyz[:4]) and len(audit) == 3
assert rigid_rmse(xyz, xyz @ R.T + t) < 1e-10
print(
    "Known metric translation, disparity bias sign and derivative, rigid APE and prefix checks passed"
)
from anchor_replay import calibrate_stereo
from stereo_odometry import gyro_between

short = [Anchor(i, i + 1, 2.0, i + 1) for i in range(10)]
heavy = [Anchor(i, i + 1, 2.1, i + 1) for i in range(10)]
cal = calibrate_stereo(short, heavy, stride=3, lag=2.0)
for i in range(1, 11):
    past = calibrate_stereo(short[:i], heavy[:i], stride=3, lag=2.0)
    assert past == cal[:i]
assert cal[0].metres == cal[1].metres == 2 and cal[2].metres > 2
it = np.arange(0, 0.3, 0.0025)
omega = np.zeros((len(it), 3))
omega[:, 1] = 0.1
r0 = gyro_between(0.01, 0.119, it, omega)
omega[it > 0.119] = 50
assert np.array_equal(r0, gyro_between(0.01, 0.119, it, omega))
print("Delayed two-source calibration and past-only gyro checks passed")

# Alternating position offsets at an odd-step anchor must disappear in the
# centered displacement. The right neighbour is available one frame later.
ticks = np.arange(20, dtype=float)
pos = np.column_stack((ticks + 0.2 * (-1.0) ** ticks, ticks * 0, ticks * 0))
observed = [Anchor(3, 8, 6, 8), Anchor(7.5, 12.5, 6, 12.7)]
corrected, gain, history = replay(ticks, pos, observed, alpha=1, center_reference=True)
assert [h[0] for h in history] == [9, 14]
np.testing.assert_allclose([h[5] for h in history], [1.2, 1.2])
for n in range(2, len(ticks) + 1):
    partial, _, _ = replay(ticks[:n], pos[:n], observed, alpha=1, center_reference=True)
    np.testing.assert_array_equal(partial, corrected[:n])
jitter = ticks + 0.1 * np.sin(ticks)
linear = np.column_stack((jitter, jitter * 0, jitter * 0))
_, _, h = replay(jitter, linear, observed, alpha=1, center_reference=True)
np.testing.assert_allclose([r[5] for r in h], [1.2, 1.2])
print("Centered parity cancellation, causal prefixes and irregular camera times passed")
