import numpy as np
import pytest
import torch
from tools.native_joint.directional import basis, row_weights
from tools.native_joint.directional_torch import rotate, separated
from tools.native_joint.uncertainty_torch import student_t_torch
from tools.native_joint.test_revision_model import fixture
from long_graph import Graph
from observer import get, run
from stats import load


def test_packet_basis_and_trace():
    B, ok = basis(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert ok.tolist() == [True, False]
    np.testing.assert_allclose(
        B @ B.transpose(0, 2, 1), np.tile(np.eye(2), (2, 1, 1)), atol=1.0e-14
    )
    e = np.array([[1.0, 8.0], [20.0, 0.0]])
    joint = row_weights(e, 0.7, "base", ok)
    np.testing.assert_allclose(row_weights(e, 0.7, "trace", ok).sum(1), joint.sum(1))
    w = row_weights(e, 0.7, "split", ok)
    assert w[0, 0] > w[0, 1]
    np.testing.assert_allclose(w[1], joint[1])


@pytest.mark.parametrize("kind", ["split", "protect_cross", "protect_along"])
@pytest.mark.parametrize("fraction", [0.5, 1.0])
def test_gradient(kind, fraction):
    e = torch.tensor(
        [[3.0, 0.5, 0.0], [0.2, 3.0, 0.8], [5.0, 0.04, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    mask = torch.tensor([True, True, False])
    dims = torch.tensor([2, 3, 2])
    cost, w = separated(e, dims, 4.0, mask, fraction, kind)
    torch.testing.assert_close(torch.autograd.grad(cost.sum(), e)[0], e * w)
    radial, original = student_t_torch(e, dims)
    torch.testing.assert_close(radial[-1], cost[-1])
    torch.testing.assert_close(original[-1].expand(3), w[-1])


def test_whitened_parallax_and_zero():
    W = torch.tensor([[[2.0, 0.0, 0.0], [0.3, 0.4, 0.0], [-1.0, 2.0, 3.0]]] * 2)
    J = torch.tensor([[[[2.0], [3.0]], [[0.0], [0.0]]]])
    B, ok = rotate(W, J)
    assert ok.tolist() == [True, False]
    torch.testing.assert_close(B[:, 2], W[:, 2])
    torch.testing.assert_close(B[1], W[1])
    torch.testing.assert_close(B.transpose(1, 2) @ B, W.transpose(1, 2) @ W)
    assert abs(float((B[0, :2, :2] @ J[0, 0])[1, 0])) < 1.0e-6


def test_native_energy():
    m, *_ = fixture()
    m.directional = 1.0
    m.axis_rule = "split"
    m.directional_mask = torch.tensor([True])
    m.targets[0, 0, 1] = 3.0
    m.membership = torch.tensor([0.25], dtype=torch.float64)
    got = m.energy(0.0, torch.zeros(6, dtype=torch.float64))
    assert got == pytest.approx(
        0.25 * 3.5 * (np.log1p(0.5**2 / 4) + np.log1p(2**2 / 4))
    )


def test_schur_projection_jacobian():
    with np.load("inputs/m3ed.npz") as data:
        g = Graph(data)
    rng = np.random.default_rng(42)
    x = g.x0 + rng.normal(size=g.n) * 0.0001
    v = rng.normal(size=g.n) * 0.1
    e, A, B, D, z = g.project(x)
    h = 1.0e-6
    numeric = (g.project(x - h * v, False)[0] - g.project(x + h * v, False)[0]) / (
        2 * h
    )
    pred = (g.sparse(np.dstack((A, B, D))) @ v).reshape(-1, 2)
    np.testing.assert_allclose(pred[g.use], numeric[g.use], rtol=1.0e-6, atol=1.0e-6)
    m = g.model("protect_cross")
    g.linearize(m, x)
    np.testing.assert_array_equal(m.directional_mask.numpy(), g.use & (g.age >= 5))


def test_replay_prefix():
    args = get("winter")
    short = run(*args, "split", limit=120)
    long = run(*args, "split", limit=200)
    assert 0 < len(short) < len(long)
    np.testing.assert_allclose(short, long[: len(short)], rtol=0.0, atol=1.0e-10)


def test_fixed_observations():
    rows = load("observer")
    assert len(rows) == 30
    for name in set(r["route"] for r in rows):
        assert (
            len(
                {(r["sha"], r["used"], r["paired"]) for r in rows if r["route"] == name}
            )
            == 1
        )
    controls = load("controls", "asymmetry", "sensitivity", "clips", "convergence")
    pairs = {}
    for r in controls:
        if r.get("age", "9") == "9":
            key = r["route"], r["gate"]
            assert pairs.setdefault(key, r["valid"]) == r["valid"]
