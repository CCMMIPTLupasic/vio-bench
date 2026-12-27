from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from .joint_packet import JointStepper, PacketNoise, _vision
from .step_vectors import basis, marginal_information
from .observer_motion import GainMixture
from .test_packet_scale import K, observations, trajectory


def turning():
    p = trajectory(3)
    p[1, 2:4] = [0.01, 0.12]
    p[:, 4:] = Rotation.from_euler("y", [0.0, 0.03, -0.01]).as_quat()
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec([0.02, 0.1, -0.02]).as_matrix()
    T[:3, 3] = [0.4, 0.11, 0.7]
    return p, T


@pytest.mark.parametrize("mode,dim", [("split", 1), ("vector", 5)])
def test_complement_and_pixel_jacobian(mode, dim):
    p, T = turning()
    step = np.diff(p[:, 1:4], axis=0)
    B = basis(step, 1.1, mode)
    mat = B.reshape(6, dim)
    np.testing.assert_allclose(step.ravel() @ mat, 0.0, atol=1.0e-15)
    np.testing.assert_allclose(
        mat.T @ mat, np.eye(dim) * np.sum(mat[:, 0] ** 2), atol=1.0e-15
    )
    if mode == "split":
        np.testing.assert_allclose(np.cross(step, B[:, :, 0]), 0.0, atol=1.0e-15)
    rows = observations(p, T, 1.12)
    _, _, A, _ = _vision(p, rows, K, T, 1.1, B)

    def residual(x):
        perturbed = p.copy()
        perturbed[1:, 1:4] += np.cumsum(B @ x[1:], axis=0) / (1.1 + x[0])
        return _vision(perturbed, rows, K, T, 1.1 + x[0])[0]

    for i, d in enumerate(1.0e-5 * np.eye(1 + dim)):
        np.testing.assert_allclose(
            (residual(d) - residual(-d)) / 2.0e-5, A[:, :, i], atol=1.0e-7
        )


@pytest.mark.parametrize("dim", [1, 3])
def test_posterior_gradient_and_scalar_projection(dim):
    rng = np.random.default_rng(dim)
    targets = rng.normal(size=(4, dim)) * 0.1
    w = np.array([19.0, 20.0, 28.0, 21.0])
    prior = np.array([0.2, 0.3, 0.2, 0.3])
    f = GainMixture(targets, w, prior)
    B = rng.normal(size=(3, 6)) * 0.1
    delta = np.array([0.09, 0.01, -0.02])
    info, grad = f.linearize_steps(delta, B)

    def cost(x):
        t = delta + B @ x
        if dim == 1:
            t = np.linalg.norm(t)
        err = w * w * np.sum((targets - t) ** 2, axis=1)
        return -np.log(np.sum(prior * w**dim / (1.0 + err / 4.0) ** 2))

    numeric = [(cost(e) - cost(-e)) / 2.0e-6 for e in np.eye(6) * 1.0e-6]
    np.testing.assert_allclose(grad, numeric, atol=1.0e-8)
    np.testing.assert_allclose(
        [info[0, 0], grad[0]], f.linearize(B[:, 0], delta - B[:, 0], 1.0)
    )


def test_velocity_window_marginal():
    A = np.random.default_rng(42).normal(size=(27, 15))
    H = np.einsum("ni,nj->ij", A, A)
    np.testing.assert_allclose(
        np.linalg.inv(marginal_information(H)), np.linalg.inv(H)[:10, :10], atol=1.0e-13
    )


def test_separate_directions_and_fallback():
    p = trajectory(3)
    truth = p.copy()
    truth[1, 2] = 0.003
    rows = observations(truth, np.eye(4), 1.0)

    def run(mode, obs):
        j = JointStepper(
            K,
            np.eye(4),
            PacketNoise(anchor_distance=5.0),
            p[0],
            keep_covariance=True,
            step_mode=mode,
        )
        result, _ = j.step(p, Rotation.identity(3), obs)
        if obs is not None:
            assert j.covariance.shape == (10, 10)
            np.linalg.cholesky(j.covariance)
        return result

    full = run("vector", rows)
    assert 0 < full[0, 2] < 0.004
    assert abs(full[0, 2] - 0.003) < abs(run("split", rows)[0, 2] - 0.003)
    np.testing.assert_array_equal(run("vector", None), run(None, None))
    assert basis(np.array([[0.0, 0.0, 0.0], [0.3, 0.1, 0.0]]), 1.0, "vector") is None


def test_cli(monkeypatch, tmp_path):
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
        "--observer-steps",
        "vector",
    ]
    monkeypatch.setattr("sys.argv", args + ["--", "--input", "images"])
    with pytest.raises(SystemExit):
        run_online.main()
    monkeypatch.setattr(
        "sys.argv",
        args
        + [
            "--profile",
            "balanced-observer",
            "--observer-motion",
            "layers",
            "--",
            "--input",
            "images",
        ],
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
    assert calls[0]["stream_tuning"]["observer_steps"] == "vector"
    assert calls[0]["observer_motion"] == "layers"


def test_endpoint_is_soft_prior_on_sum_not_individual_steps():
    p, _ = turning()
    steps = np.diff(p[:, 1:4], axis=0)
    B = basis(steps, 1.1, "vector")
    Bs = basis(steps, 1.1, "endpoint")
    sigma = 0.1 * np.linalg.norm(B[:, :, 0])
    S = B.sum(0) / sigma
    cov = np.linalg.inv(np.eye(5) + S.T @ S)
    full, soft = B.reshape(6, 5), Bs.reshape(6, 5)
    np.testing.assert_allclose(soft @ soft.T, full @ cov @ full.T, atol=1e-14)
    assert np.linalg.matrix_rank(soft) == 5
    assert np.linalg.norm(Bs.sum(0)) < np.linalg.norm(B.sum(0))
