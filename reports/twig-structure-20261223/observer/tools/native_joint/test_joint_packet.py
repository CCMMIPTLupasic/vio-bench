import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from .joint_packet import _vision, refine_joint, PacketNoise
from .test_packet_scale import K, trajectory, observations


@pytest.mark.parametrize("target", [-1, 1, 2.5, True])
def test_invalid_preferred_tracks(target):
    with pytest.raises(ValueError, match="preferred_tracks"):
        PacketNoise(min_tracks=2, preferred_tracks=target)


def test_prefer_parallax_after_rejection_and_preserve_ties():
    from .joint_packet import _support

    def selected(px, target=2):
        x = np.asarray([*px, 41, 42, 43])
        ratios = np.ones_like(x)
        ratios[-3:-1] = [0, 4]
        epi = np.zeros_like(x)
        epi[-1] = 2
        mask, count = _support(ratios, x, epi, PacketNoise(min_tracks=2, preferred_tracks=target))
        assert count == len(x[mask])
        return x[mask].tolist()
    assert selected([9, 10, 11]) == [11]
    assert selected([11, 12]) == [11, 12]
    assert selected([11, 13, 13, 14]) == [13, 13, 14]
    assert selected([11, 20, 25, 30]) == [20, 25, 30]
    assert selected([11, 20, 25, 30], 0) == [11, 20, 25, 30]


@pytest.mark.parametrize("threshold", [0, -1, 2.5, True])
def test_min_tracks_positive_integer(threshold):
    with pytest.raises(ValueError, match="min_tracks"):
        PacketNoise(min_tracks=threshold)


def test_cross_track_limit_changes_support_not_parallax():
    tr = trajectory(3)
    rows = observations(tr, np.eye(4), 1.14)
    rows[:, 5] += 1.1  # image y is perpendicular to translation along x
    def support(limit):
        _, h = refine_joint(tr, np.arange(3), Rotation.identity(3), np.ones(3, bool),
                            lambda k: rows, K, np.eye(4), PacketNoise(cross_track_px=limit))
        return h[0][3]
    assert support(1.) == 0
    assert support(1.2) == len(rows)
    with pytest.raises(ValueError):
        PacketNoise(cross_track_px=np.nan)


def test_min_tracks_controls_update_at_boundary_with_scale_history():
    tr = trajectory(3)
    rows = observations(tr, np.eye(4), 1.14)[:8]
    def run(limit):
        return refine_joint(tr, np.arange(3), Rotation.identity(3), np.ones(3, bool),
                            lambda k: rows, K, np.eye(4),
                            PacketNoise(min_tracks=limit, anchor_distance=5))
    _, default = run(10)
    support = default[0][3]
    assert 0 < support <= 8
    _, accepted = run(support)
    _, skipped = run(support + 1)
    assert accepted[0][2] == pytest.approx(1.14, abs=.001)
    assert skipped[0][2] == default[0][2] == 1.


def test_pixel_derivatives_include_extrinsics_midpoint_and_reverse_tracks():
    tr = trajectory(3)
    tr[:, 4:] = Rotation.from_euler('y', [0., .02, .05]).as_quat()
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec([.02, .1, -.02]).as_matrix()
    T[:3, 3] = [.4, .11, .7]
    rows = observations(tr, T, 1.14)
    s = 1.07
    r, J, A, k = _vision(tr, rows, K, T, s)
    d = np.random.default_rng(42).normal(size=(3, 3))
    def residual(eps):
        p = tr.copy()
        p[:, 4:] = (Rotation.from_rotvec(eps*d)*Rotation.from_quat(tr[:, 4:])).as_quat()
        steps = Rotation.from_rotvec(.5*eps*(d[1:]+d[:-1])).apply(np.diff(tr[:, 1:4], axis=0))
        p[1:, 1:4] = p[0, 1:4] + np.cumsum(steps, axis=0)
        return _vision(p, rows, K, T, s+eps)[0]
    numeric = (residual(1.e-6)-residual(-1.e-6))/2.e-6
    expect = np.einsum('nij,nj->ni', J, np.diff(d, axis=0)[k])+A
    np.testing.assert_allclose(expect, numeric, atol=1e-6)


def test_joint_corrects_both_angle_and_scale_without_revising_prefix():
    tr = trajectory(8)
    used = tr.copy()
    used[1, 4:] = Rotation.from_rotvec([.0008, .001, -.0009]).as_quat()
    def replay(n):
        return refine_joint(used[:n], np.arange(n), Rotation.identity(n), np.ones(n, bool),
                            lambda k: observations(tr[k:k+3], np.eye(4), 1.14), K, np.eye(4))
    short, short_h = replay(5)
    y, h = replay(8)
    assert h[:2] == short_h
    np.testing.assert_array_equal(y[:5], short)
    assert Rotation.from_quat(y[1, 4:]).magnitude() < .0004
    np.testing.assert_allclose(np.diff(y[:7, 1]), .228, atol=.001)
    np.testing.assert_allclose(y[-1, 1]-y[-2, 1], .2)
    assert h[0][5] > 0


def test_no_correction_on_gaps_or_no_support():
    seen = []
    def observe(k):
        seen.append(k)
        return np.empty((0, 7))
    tr = trajectory()
    out, _ = refine_joint(tr, np.array([0, 1, 2, 4, 5, 6, 7]), Rotation.identity(7),
                          np.array([True]*6+[False]), observe, K, np.eye(4))
    assert seen == [0]
    np.testing.assert_allclose(out, tr)
    with pytest.raises(ValueError):
        PacketNoise(bias=0)


def test_scale_anchor_uses_only_previous_supported_steps():
    tr = trajectory(9)
    rows = observations(tr[:3], np.eye(4), 1.15)
    rows[:60, 4] -= .45
    def replay(n, anchor):
        return refine_joint(tr[:n], np.arange(n), Rotation.identity(n), np.ones(n, bool),
                            lambda k: rows, K, np.eye(4), PacketNoise(anchor_distance=anchor))
    control, h = replay(9, 0)
    y, hist = replay(9, 5.)
    prefix, _ = replay(5, 5.)
    np.testing.assert_array_equal(prefix, y[:5])
    np.testing.assert_array_equal(y[:3], control[:3])
    assert abs(h[0][6]) > 1e-6
    offset = 0.
    distance = 5.
    for ref, actual in zip(h, hist):
        assert actual[2] == pytest.approx(ref[2]*np.exp(-offset/distance))
        median = ref[2]-ref[6]
        offset += .4*median*np.clip(np.log(ref[2]/median), -.04, .04)
        distance += .4*median


def test_invalid_noises():
    for field in ('depth_rel', 'anchor_distance', 'end_weight', 'pixel', 'camera_y_angle'):
        with pytest.raises(ValueError):
            PacketNoise(**{field: -1})


def test_camera_axis_prior_rotates_with_world_frame():
    tr = trajectory(3)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec([.1, -.02, .27]).as_matrix()
    rows = observations(tr, T, 1.06)
    tr[1, 4:] = Rotation.from_rotvec(.003*T[:3, 1]).as_quat()
    change = Rotation.from_rotvec([.35, -.2, .8])
    moved = tr.copy()
    moved[:, 1:4] = change.apply(tr[:, 1:4])
    moved[:, 4:] = (change*Rotation.from_quat(tr[:, 4:])).as_quat()

    def replay(poses, sigma):
        return refine_joint(poses, np.arange(3), Rotation.identity(3), np.ones(3, bool),
                            lambda k: rows, K, T, PacketNoise(camera_y_angle=sigma, end_weight=2))[0]

    base = replay(tr, None)
    np.testing.assert_array_equal(replay(tr, .002), base)
    result, other = replay(tr, .006), replay(moved, .006)
    assert np.linalg.norm(result[:, 4:]-base[:, 4:]) > 1e-7
    np.testing.assert_allclose(change.apply(result[:, 1:4]), other[:, 1:4], atol=1e-10)
    expected = change * Rotation.from_quat(result[:, 4:])
    np.testing.assert_allclose(expected.as_matrix(), Rotation.from_quat(other[:, 4:]).as_matrix(),
                               atol=1e-10)
