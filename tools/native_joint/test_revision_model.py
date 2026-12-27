"""CPU checks of the shared nonlinear measurement/step contract, no neural model."""

from types import SimpleNamespace
import torch
import numpy as np
import pytest
from tools.native_joint.revision_model import RevisionModel
from tools.native_joint.revisions_torch import TensorObservations
from tools.native_joint.uncertainty_torch import student_t_torch

D = torch.float64


def block(A, B):
    b, n, m, p, q = A.shape
    _, _, k, r, s = B.shape
    return (
        (
            A.permute(0, 1, 3, 2, 4).reshape(b, n * p, m * q)
            @ B.permute(0, 1, 3, 2, 4).reshape(b, m * r, k * s)
        )
        .reshape(b, n, p, k, s)
        .permute(0, 1, 3, 2, 4)
    )


def pose_retract(T, dx, ids):
    out = T.clone()
    out[0, ids, :3, 3] += dx[0, :, :3]
    return out


def depth_retract(rho, dz, ids):
    out = rho.clone()
    out[:, ids] += dz
    return out


def project(T, P, K, ii, jj, kk):
    # This fixture permits translation increments; analytic native SO3 Jacobians
    # have separate runtime tests. The point is joint pose/depth step consistency.
    p = P[0, kk, :, 0, 0]
    ray = torch.stack((p[:, 0], p[:, 1], torch.ones_like(p[:, 0])), -1)
    X = ray / p[:, 2, None] + T[0, jj, :3, 3] - T[0, ii, :3, 3]
    xy = X[:, :2] / X[:, 2, None]
    return xy[None, :, None, None, :], (X[:, 2] > 0)[None].to(D)


def geometry(T, P, K, ii, jj, kk):
    p = P[0, kk, :, 0, 0]
    z = 1 / p[:, 2] + T[0, jj, 2, 3] - T[0, ii, 2, 3]
    rho = 1 / z
    Z = torch.zeros((len(z), 6), dtype=D)
    return rho, Z, Z, torch.zeros((len(z), 1), dtype=D), z > 0


def fixture():
    m = object.__new__(RevisionModel)
    m.slam = SimpleNamespace(n=2)
    m.nu = 4.0
    m.backtracks = 12
    m.out = None
    m.membership = None
    m.steps = 0
    m.summary = {}
    m.ii = torch.tensor([0])
    m.jj = torch.tensor([1])
    m.kk = torch.tensor([0])
    m.targets = torch.tensor([[[1.5, 1.0]]], dtype=D)
    m.rho = torch.tensor([0.2], dtype=D)
    m.geometry = geometry
    m.M = torch.eye(3, dtype=D)[None]
    m.pixel_support = torch.tensor([True])
    m.depth_support = torch.tensor([True])
    m.dims = torch.tensor([3])
    T = torch.eye(4, dtype=D).repeat(1, 2, 1, 1)
    P = torch.tensor([[[[[1.0]], [[1.0]], [[0.2]]]]], dtype=D)
    K = torch.ones((1, 2, 4), dtype=D)
    E = torch.zeros((1, 1, 1, 6, 1), dtype=D)
    E[0, 0, 0, 0, 0] = 0.5
    Q = torch.ones((1, 1, 1, 1), dtype=D)
    w = torch.ones_like(Q) * 0.1
    m.birth(
        torch.tensor([0]),
        torch.tensor([0.2], dtype=D),
        torch.tensor([0.2], dtype=D),
        torch.tensor([100.0], dtype=D),
    )
    m.bind_objective(
        T,
        P,
        K,
        1,
        E,
        Q,
        w,
        bounds=[0.0, 0.0, 100.0, 100.0],
        project=project,
        pose_retract=pose_retract,
        depth_retract=depth_retract,
        block_matmul=block,
    )
    return m, T, P, E, Q, w


@pytest.mark.parametrize("membership", [None, 0.2])
def test_exact_cost_uses_joint_uniform_pose_and_depth_step(membership):
    m, T, P, E, Q, w = fixture()
    dx = torch.tensor([2.0, 0, 0, 0, 0, 0], dtype=D).reshape(1, 1, 1, 6, 1)
    m.membership = None if membership is None else torch.tensor([membership], dtype=D)
    alpha = 0.125
    # Independent explicit state update. Depth and pose BOTH use alpha.
    full_dz = 0.1 - 0.5 * 2.0
    rhonew = 0.2 + alpha * full_dz
    xy = torch.tensor([1.0 + alpha * 2 * rhonew, 1.0], dtype=D)
    residual = torch.cat((m.targets[0, 0] - xy, torch.tensor([0.2 - rhonew], dtype=D)))
    expected = (
        student_t_torch(residual[None], m.dims)[0].sum() * (1 if membership is None else membership)
        + student_t_torch(
            torch.tensor([[10 * (0.2 - rhonew)]], dtype=D), torch.tensor([1])
        )[0].sum()
    )
    assert m.energy(alpha, dx) == pytest.approx(float(expected), rel=1e-12)
    assert torch.equal(T, torch.eye(4, dtype=D).repeat(1, 2, 1, 1))
    assert P[0, 0, 2, 0, 0] == 0.2


def test_true_cost_backtracking_scales_depth_together_and_never_uses_quadratic_as_cost():
    m, _, _, _, _, _ = fixture()
    dx = torch.tensor([2.0, 0, 0, 0, 0, 0], dtype=D).reshape(1, 1, 1, 6, 1)
    before = m.energy(0.0, dx)
    result = m.visual_step(dx)
    assert 0 < m.step_alpha < 1
    assert torch.equal(result, m.step_alpha * dx)
    assert m.energy(m.step_alpha, dx) <= before


def test_candidate_cannot_reduce_error_by_dropping_an_original_factor():
    m, _, _, _, _, _ = fixture()
    dx = torch.tensor([0.0, 0, -100.0, 0, 0, 0], dtype=D)
    assert m.energy(1.0, dx) == float("inf")


def test_rejected_nonfinite_current_objective_fails_explicitly():
    m, _, _, _, _, _ = fixture()
    m.targets[:] = float("nan")
    with pytest.raises((FloatingPointError, ValueError)):
        m.visual_step(torch.zeros(6, dtype=D))


@pytest.mark.parametrize("factor", [1.0, 0.125])
def test_joint_rows_match_direct_correlated_factor_and_robust_depth_suppression(factor):
    m, T, P, _, _, _ = fixture()
    m.membership = torch.tensor([factor], dtype=D)
    m._measurements = lambda: None
    m.o = TensorObservations(
        torch.tensor([0]),
        torch.eye(2, dtype=D)[None],
        torch.tensor([3]),
        torch.tensor([3]),
    )
    m.raw = torch.ones((1, 2), dtype=D)
    m.precision = torch.tensor([10000.0], dtype=D)
    m.gradient = torch.tensor([[0.02, -0.01]], dtype=D)
    m.extra = torch.zeros(1, dtype=D)
    m.map_unknown_fraction = 0.0
    m.buffer = SimpleNamespace(summary={})
    m.rho = torch.tensor([0.2], dtype=D)
    K = torch.ones((1, 2, 4), dtype=D)
    J = torch.ones((1, 1, 2, 6), dtype=D)
    Jz = J[..., :1]
    rows = m.rows(
        T,
        P,
        K,
        torch.tensor([[[40.0, 0.0]]], dtype=D),
        J,
        J,
        Jz,
        torch.ones((1, 1), dtype=D),
    )
    r, Ji, Jj, Jz, w = rows
    assert r.shape == (1, 1, 3, 1) and Ji.shape == (1, 1, 3, 6)
    assert r[0, 0, 2, 0] == -80  # 100 * (rD - g^T rU)
    direct_cost, direct_weight = student_t_torch(r[0, :, :, 0], m.dims)
    assert m.data_cost == pytest.approx(factor * direct_cost.item())
    torch.testing.assert_close(w[0, :, 0, 0], factor * direct_weight)
    assert w.max() < 0.002  # Bad pixel link weakens ALL three coordinates.


def test_native_validity_is_patch_shaped_and_checked_at_center():
    m, *_ = fixture()
    old = m.project

    def patch_project(*args):
        xy, v = old(*args)
        return xy.expand(1, 1, 3, 3, 2), v[:, :, None, None].expand(1, 1, 3, 3)

    m.project = patch_project
    assert np.isfinite(m.energy(0.0, torch.zeros(6, dtype=D)))


def test_predicted_pixel_outside_image_remains_in_objective_without_barrier():
    m, *_ = fixture()
    dx = torch.tensor([-100.0, 0, 0, 0, 0, 0], dtype=D)
    cost = m.energy(1.0, dx)
    assert np.isfinite(cost) and cost > m.energy(0.0, dx)


@pytest.mark.parametrize("ratio", [0.5, 0.25])
def test_early_stereo_birth_prior_agrees_with_acceptance_without_mutation(ratio):
    m, *_ = fixture()
    m.early_stereo_ratio = ratio
    p = torch.tensor([100.0], dtype=D)
    prior = torch.tensor([0.3], dtype=D)
    rho = torch.tensor([0.2], dtype=D)
    dx = torch.zeros(6, dtype=D)
    m.birth(torch.tensor([0]), rho, rho, p)
    original = m.energy(0.0, dx)
    for _ in range(2):
        w = m.birth(torch.tensor([0]), rho, prior, p)
        assert w.item() == pytest.approx(100 * ratio * 5 / (4 + ratio))
        expected = 2.5 * np.log1p(ratio / 4)
        assert m.energy(0.0, dx) - original == pytest.approx(expected)
    assert p.item() == 100.0


@pytest.mark.parametrize("ratio", [0.5, 0.25])
def test_early_stereo_preserves_pixel_information_and_missing_depth(ratio):
    m, T, P, *_ = fixture()
    m.early_stereo_ratio = ratio
    m._measurements = lambda: None
    m.map_unknown_fraction = 0.0
    m.buffer = SimpleNamespace(summary={})
    m.ii = torch.tensor([0, 0, 4, 0, 0])
    m.jj = torch.tensor([1, 3, 0, 2, 0])
    m.kk = torch.zeros(5, dtype=torch.long)
    m.raw = torch.ones((5, 2), dtype=D)
    m.o = SimpleNamespace(covariance_px2=torch.eye(2, dtype=D).expand(5, 2, 2))
    m.rho = torch.full((5,), 0.2, dtype=D)
    m.precision = torch.tensor([100., 100., 100., 0., 100.], dtype=D)
    m.gradient = torch.zeros((5, 2), dtype=D)
    m.extra = torch.full((5,), 0.01, dtype=D)
    J = torch.ones((1, 5, 2, 6), dtype=D)
    for _ in range(2):
        m.rows(T.repeat(1, 3, 1, 1), P, None, J[..., 0], J, J, J[..., :1],
               torch.ones(1, 5, dtype=D))
        torch.testing.assert_close(m.M[:, :2, :2], m.o.covariance_px2)
        np.testing.assert_allclose(m.M[:, 2, 2].numpy(),
                                   [1/np.sqrt(.01/ratio + .01)] * 2 + [1/np.sqrt(.02), 0, 0])
        assert m.depth_support.tolist() == [True, True, True, False, False]
    assert m.precision.tolist() == [100., 100., 100., 0., 100.]
