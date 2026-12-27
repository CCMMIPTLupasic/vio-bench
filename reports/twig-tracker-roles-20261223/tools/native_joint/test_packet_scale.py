import numpy as np
from scipy.spatial.transform import Rotation

from .packet_scale import bridge, integrated_rotation, measure, refine


def trajectory(n=7):
    tr = np.zeros((n, 8))
    tr[:, 0] = np.arange(n)*.1
    tr[:, 1] = np.arange(n)*.2
    tr[:, 7] = 1.
    return tr


K = np.array([[500., 0., 320.], [0., 500., 200.], [0., 0., 1.]])


def observations(tr, T, gain):
    r = Rotation.from_quat(tr[:, 4:])
    cameras = r.as_matrix() @ T[:3, :3]
    p = tr[:, 1:4]*gain+r.apply(T[:3, 3])
    xyz = np.random.default_rng(42).uniform([-1., -.5, 2.], [1., .5, 6.], size=(50, 3))
    points = [(xyz-x) @ m for x, m in zip(p, cameras)]
    pixels = [v[:, :2]/v[:, 2, None]*500+K[:2, 2] for v in points]
    return np.vstack([np.column_stack([np.full(len(xyz), i), np.full(len(xyz), j),
                                      pixels[i], pixels[j], 1/points[i][:, 2]])
                      for i, j in ((0, 1), (1, 0), (1, 2), (2, 1))])


def test_recover_scale_with_extrinsics_and_turn():
    tr = trajectory(3)
    tr[:, 4:] = Rotation.from_euler('y', [0., .02, .05]).as_quat()
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec([.02, .1, -.02]).as_matrix()
    T[:3, 3] = [.4, .11, .7]
    rows = observations(tr, T, 1.14)
    _, ratios, _, epi = measure(tr, rows, K, T)
    np.testing.assert_allclose(ratios, 1.14, atol=1e-10)
    np.testing.assert_allclose(epi, 0., atol=1e-10)


def test_bridge_interpolates_in_time_and_keeps_endpoints():
    tr = trajectory(3)
    tr[1, 0] = .05
    tr[2, 4:] = Rotation.from_euler("y", .14).as_quat()
    gyro = Rotation.from_euler("y", [.4, .44, .50])
    y = bridge(tr, gyro)
    np.testing.assert_array_equal(y[[0, 2]], tr[[0, 2]])
    np.testing.assert_allclose(y[1, 1], .1)
    np.testing.assert_allclose(Rotation.from_quat(y[1, 4:]).as_rotvec(), [0., .05, 0.], atol=1e-10)


def test_history_is_past_only_and_incomplete_tail_is_preserved():
    true = trajectory(8)
    tr = true.copy()
    tr[1:7:2, 1] -= .1
    def observe(k):
        return observations(true[k:k+3], np.eye(4), 1.1)

    def replay(n):
        return refine(tr[:n], np.arange(n), Rotation.identity(n), np.ones(n, bool),
                      observe, K, np.eye(4))
    short, short_history = replay(5)
    y, history = replay(8)
    assert history[0][1] is False and history[1][1] is True
    assert history[:2] == short_history
    np.testing.assert_array_equal(y[:5], short)
    np.testing.assert_allclose(np.diff(y[2:7, 1]), .22)
    np.testing.assert_allclose(y[-1, 1]-y[-2, 1], .2)
    np.testing.assert_array_equal(y[:, 0], tr[:, 0])


def test_no_motion_evidence_keeps_original_and_skips_gaps():
    tr = trajectory()
    seen = []
    def observe(k):
        seen.append(k)
        return np.empty((0, 7))
    y, history = refine(tr, np.array([0, 1, 2, 4, 5, 6, 7]), Rotation.identity(7),
                        np.ones(7, bool), observe, K, np.eye(4))
    assert seen == [0, 4]
    assert all(row[2] == 1 for row in history)
    np.testing.assert_allclose(y, tr)


def test_gyro_samples_use_latest_available_bias_only():
    t = np.arange(6)*.1
    stamps = np.arange(51)*.01
    rates = np.tile([0., .01, 0.], (len(stamps), 1))
    g, valid = integrated_rotation(t, stamps, rates, [(2, np.array([0., .01, 0.]))])
    assert np.all(valid)
    np.testing.assert_allclose(g.as_rotvec()[:, 1], np.minimum(t, .2)*.01, atol=1e-10)
