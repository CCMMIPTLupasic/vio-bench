"""Numerical and streaming contracts for balanced-velocity."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from .gravity_window import ForceIntegral
from .joint_packet import JointStepper, PacketNoise
from .run_online import parameters, stream_tuning
from .streaming import PoseStream, StreamTuning
from .test_packet_scale import K, observations, trajectory
from .velocity_window import VelocityWindow, _node, _pair, _prior, _solve


def test_velocity_is_opt_in():
    label = "balanced-velocity"
    assert parameters(label, {}) == parameters("balanced-turn-check", {})
    assert stream_tuning(label) == dict(stream_tuning("balanced-turn-check"), velocity_window=True)
    with pytest.raises(ValueError):
        parameters(label, {"first_estimate": True})
    with pytest.raises(ValueError):
        parameters(label, {"anchor_lag": 0})


def test_world_force_and_second_integral_with_irregular_exposures():
    times = np.arange(600) * .005
    f = np.array([.3, -.2, 9.79])
    state = ForceIntegral(times, np.tile(f, (len(times), 1)))
    for t in [.013, .054, .055, .056, .289, 1.26]:
        state.advance(t, Rotation.identity())
        # The first frame holds the most recent prior reading (t=.010).
        np.testing.assert_allclose(state.impulse, f*(t-.01), atol=1.e-12)
        np.testing.assert_allclose(state.second, .5*f*(t-.01)**2, atol=1.e-12)
    with pytest.raises(ValueError, match="clock"):
        state.advance(1.26, Rotation.identity())


def test_no_extrapolation_past_stale_data():
    state = ForceIntegral(np.array([0., .01, .02]), np.ones((3, 3)))
    state.advance(.01, Rotation.identity())
    with pytest.raises(ValueError, match="Stale"):
        state.advance(.1, Rotation.identity())


def test_packet_covariance_is_discarded_on_missed_fit():
    poses = trajectory(5)
    state = JointStepper(K, np.eye(4), PacketNoise(), poses[0], keep_covariance=True)
    state.step(poses[:3], Rotation.identity(3), observations(poses[:3], np.eye(4), 1.03))
    assert np.min(np.linalg.eigvalsh(state.covariance)) > 0
    state.step(poses[2:], Rotation.identity(3), None)
    assert state.covariance is None


@pytest.mark.parametrize("sigma,bound", [(1.e-5, .0075), (.012, .03), (1., .12)])
def test_relative_scale_prior_has_finite_bounds(sigma, bound):
    c = np.eye(10)*1.e-6
    c[-1, -1] = sigma**2
    P = _prior(c, 1.)
    assert np.sqrt(P[-1, -1]) == pytest.approx(bound)
    assert np.min(np.linalg.eigvalsh(P)) > 0


@pytest.mark.parametrize("size", [3, 5, 16])
def test_banded_solution_matches_full_normal_equations(size):
    rng = np.random.default_rng(411)
    nodes = []
    H = np.zeros((7*size+9, 7*size+9))
    b = np.zeros(7*size+9)
    H[-9:, -9:] = np.diag(np.repeat([1.e-6, .15**-2, .003**-2], 3))
    pairs = []
    for k in range(size):
        q = Rotation.from_rotvec(rng.normal(0., .02, 3))
        v = rng.normal(0., .15, 3)
        f = np.array([0., 0., 9.8]) * (.2 * k) + v
        node = _node(.2*k, q, q, v, f, None, 1.)
        nodes.append(node)
        sl = slice(k*7, (k+1)*7)
        H[sl, sl] += node.normal
        if k:
            info, rhs = _pair(nodes[k-1], node)
            pairs.append((info, rhs))
            idx = np.r_[7*(k-1):7*(k+1), 7*size:7*size+9]
            H[np.ix_(idx, idx)] += info
            b[idx] += rhs
    dense = np.linalg.solve(H, b)[:-9].reshape(size, 7)
    np.testing.assert_allclose(_solve(nodes, pairs), dense, rtol=1.e-6, atol=1.e-10)


def test_packet_prefix_and_immutable_outputs():
    t = np.arange(5001) * .005
    f = np.tile([0., -9.81, 0.], (len(t), 1))
    poses = trajectory(211)
    poses[:, 1] += .005*np.sin(np.arange(len(poses)))
    def run(times, force, rows):
        state = VelocityWindow(times, force)
        snapshots, live = [], []
        for i, p in enumerate(rows):
            batch = state.advance(p, p[4:], True)
            assert len(batch) == (1 if i == 0 else 0 if i % 2 else 2)
            live.extend(batch)
            snapshots.extend(x.copy() for x in batch)
        np.testing.assert_array_equal(live, snapshots)
        assert len(state.recent) == 4 and len(state.nodes) <= 16
        return np.array(live)

    x = run(t, f, poses)
    end = poses[126, 0]
    mask = t <= end
    y = run(t[mask], f[mask], poses[:127])
    np.testing.assert_array_equal(x[:127], y)
    f[~mask] += [.4, .5, .6]
    z = run(t, f, poses)
    np.testing.assert_array_equal(x[:127], z[:127])


def test_constant_motion_no_tracks_and_odd_tail():
    t = np.arange(900) * .005
    f = np.tile([0., -9.81, 0.], (len(t), 1))
    poses = trajectory(40)
    stream = PoseStream(np.eye(4), K, t, f*0, f,
                        tuning=StreamTuning(**stream_tuning("balanced-velocity")))
    stream.course._observe = lambda *_: None
    out = []
    for p in poses:
        out.extend(stream.push(p, p, None, lambda: None))
    out.extend(stream.flush())
    assert stream.flush() == []
    np.testing.assert_allclose(out, poses, atol=1.e-9)


def test_observer_has_independent_opt_in():
    assert parameters("balanced-observer", {}) == parameters("balanced-velocity", {})
    assert stream_tuning("balanced-observer") == dict(
        stream_tuning("balanced-velocity"), tilt_observer=True)
    with pytest.raises(ValueError):
        parameters("balanced-observer", {"anchor_lag": 0})


@pytest.mark.parametrize("epoch", [0., 1_730_000_000.])
def test_observer_prefix_with_unaligned_clock_and_gravity(epoch):
    # The final available IMU sample precedes each camera timestamp.
    stamps = np.arange(4600) * .005 + epoch
    force = np.tile([0., -9.81, 0.], (len(stamps), 1))
    poses = trajectory(201)
    poses[:, 0] += epoch + .002
    poses[:, 4:] = Rotation.from_euler("x", .02*np.sin(.07*np.arange(len(poses)))).as_quat()

    def feed(t, f, rows):
        stream = VelocityWindow(t, f, observer=True)
        result = []
        for p in rows:
            result.extend(stream.advance(p, np.array([0., 0., 0., 1.]), True))
        state = stream.gravity.observer
        assert np.isfinite(state.x).all()
        assert 0. < state.weight < 1.
        assert len(state.vibration) <= 602
        assert len(state.long) <= 67
        return np.array(result)

    u = feed(stamps, force, poses)
    mask = stamps <= poses[140, 0]
    v = feed(stamps[mask], force[mask], poses[:141])
    np.testing.assert_array_equal(u[:141], v)
    assert np.isfinite(u).all()
    np.testing.assert_allclose(np.linalg.norm(u[:, 4:], axis=1), 1., atol=1.e-10)


def test_scale_continuity_requires_a_velocity_window():
    label = "balanced-continuity"
    assert parameters(label, {}) == parameters("balanced-observer", {})
    assert stream_tuning(label) == dict(stream_tuning("balanced-observer"), scale_continuity=True)
    t = np.arange(500) * .01
    with pytest.raises(ValueError, match="Scale continuity"):
        PoseStream(np.eye(4), K, t, np.zeros((500, 3)), np.zeros((500, 3)),
                   tuning=StreamTuning(scale_continuity=True))


def test_scale_observation_rejects_short_or_missing_geometry():
    from .velocity_window import ScaleEvidence
    assert ScaleEvidence.measure(1., .05, .1, np.eye(10)) is None
    assert ScaleEvidence.measure(1., .1, .1, None) is None
    assert ScaleEvidence.measure(np.nan, .1, .1, np.eye(10)) is None
    assert ScaleEvidence.measure(1., .1, np.inf, np.eye(10)) is None
    good = ScaleEvidence.measure(1.05, .2, .22, np.eye(10))
    assert good.reference == pytest.approx(.5*np.log(1.05*1.1))


def test_scale_continuity_penalizes_differences_not_a_constant_offset():
    from .velocity_window import ScaleEvidence
    a = ScaleEvidence(.01, .04)
    b = ScaleEvidence(.03, .07)
    normal, rhs = np.zeros((23, 23)), np.zeros(23)
    b.constrain(a, normal, rhs)
    direction = np.eye(23)[10]-np.eye(23)[3]
    weight = 1./(.015**2 + .02**2)
    np.testing.assert_allclose(normal, weight*np.outer(direction, direction))
    np.testing.assert_allclose(rhs, -.03*weight*direction)
    x = np.zeros(23)
    x[3], x[10] = .05, .02
    np.testing.assert_allclose(normal @ x, rhs, atol=1.e-12)
    np.testing.assert_allclose(normal @ np.ones(23), 0.)
