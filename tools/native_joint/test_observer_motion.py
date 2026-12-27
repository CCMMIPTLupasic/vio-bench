from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from .observer_motion import GainMixture, ObserverMotion
from .joint_packet import JointStepper, PacketNoise
from .test_packet_scale import K, observations, trajectory


@pytest.mark.parametrize("dim", [1, 3])
def test_mixture_gradient_and_duplicate_invariance(dim):
    step = np.array([-0.021, 0.026, 0.13])
    lever = np.array([0.002, 0.007, -0.001])
    gain = 1.17
    targets = (
        np.array([[0.12], [0.19]])
        if dim == 1
        else np.array([[0, 0, 0.1], [-0.03, 0.01, 0.16]])
    )
    w = np.array([29.0, 42.0])
    prior = np.array([0.4, 0.6])
    factor = GainMixture(targets, w, prior)

    def cost(x):
        d = x * step + lever
        mu = np.linalg.norm(d) if dim == 1 else d
        q = w**2 * np.sum((mu - targets) ** 2, axis=1)
        return -np.log(np.sum(prior * w**dim / (1.0 + q / 4.0) ** 2))

    h = 1.0e-6
    info, grad = factor.linearize(step, lever, gain)
    assert info > 0
    assert grad == pytest.approx(
        (cost(gain + h) - cost(gain - h)) / (2 * h), rel=1.0e-6
    )
    repeated = GainMixture(np.tile(targets, (2, 1)), np.tile(w, 2), np.tile(prior, 2))
    np.testing.assert_allclose(repeated.linearize(step, lever, gain), [info, grad])


@pytest.mark.parametrize("mode", ["length", "layers", "depth", "depth-mean"])
def test_silent_without_support_and_recover(mode):
    f = ObserverMotion(mode, K, np.eye(4), 45.0)
    im = np.zeros((36, 36), dtype="B")
    for _ in range(3):
        f.frame(Rotation.identity(), im, im)
    assert f.packet([0.0, 0.1, 0.2], None) is None
    assert f.pairs == 2 and f.usable == 0 and not f.edges
    if mode.startswith("depth"):
        f._bank = lambda image, rho, R: np.tile([0.2, 0.0, 0.0, 12.0], (4, 1))
    for _ in range(2):
        f.frame(Rotation.identity(), im, im)
    rows = observations(trajectory(3), np.eye(4), 1.0)
    saved = rows.copy()
    factors = f.packet([0.2, 0.3, 0.4], rows)
    assert all(factors)
    np.testing.assert_array_equal(rows, saved)
    assert f.pairs == 4 and f.usable == 2 and not f.edges


def test_camera_lever_not_scaled_and_factor_reaches_solver():
    tr = trajectory(3)
    r = Rotation.from_euler("y", [0.0, 0.02, 0.06])
    tr[:, 4:] = r.as_quat()
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec([0.02, 0.1, -0.02]).as_matrix()
    T[:3, 3] = [0.4, 0.11, 0.7]
    rows = observations(tr, T, 1.14)

    def estimate(gain):
        p = tr[:, 1:4] * gain + r.apply(T[:3, 3])
        d = np.einsum("nji,nj->ni", r[:-1].as_matrix() @ T[:3, :3], np.diff(p, axis=0))
        motion = [GainMixture(x[None, :], [1000.0], [1.0]) for x in d]
        j = JointStepper(K, T, PacketNoise(), tr[0], keep_covariance=True)
        _, stats = j.step(tr, r, rows, motion=motion)
        assert j.covariance is not None
        return stats[1]

    assert estimate(1.14) == pytest.approx(1.14, abs=1.0e-7)
    assert estimate(1.145) > 1.14


def test_registered_depth_setup():
    from .online_runtime import Session

    session = Session.__new__(Session)
    session.right = session.stereo = None
    session.observer_motion = "length"
    calls = []
    session.parameters = {}
    stream = SimpleNamespace(enable_motion=lambda *args: calls.append(args))
    session.callback = SimpleNamespace(consumer=SimpleNamespace(stream=stream))
    with pytest.raises(ValueError, match="stereo_fb"):
        session.set_source(SimpleNamespace(noise={}))
    session.set_source(SimpleNamespace(noise=dict(stereo_fb=17.0)))
    assert calls == [("length", 17.0)]


def test_observer_motion_cli(monkeypatch, tmp_path):
    import torch
    from . import run_online

    cfg = tmp_path / "config.json"
    cfg.write_text("{}")
    args = [
        "run_online",
        "--entry",
        "entry.py",
        "--out",
        str(tmp_path / "result"),
        "--measurement-config",
        str(cfg),
        "--gyro-config",
        str(cfg),
        "--observer-motion",
        "depth",
    ]
    for flags in (
        [],
        ["--profile", "balanced-observer", "--short-scale", "--right", "cam1"],
    ):
        monkeypatch.setattr("sys.argv", args + flags + ["--", "--input", "images"])
        with pytest.raises(SystemExit):
            run_online.main()
    monkeypatch.setattr(
        "sys.argv", args + ["--profile", "balanced-observer", "--", "--input", "images"]
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(total_memory=2**34),
    )
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda *a, **kw: None
    )
    calls = []
    monkeypatch.setattr(
        run_online, "run", lambda entry, args, options, **kw: calls.append(options)
    )
    run_online.main()
    assert calls[0]["observer_motion"] == "depth"
