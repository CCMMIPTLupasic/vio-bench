import numpy as np
import torch

from .geometry_gate import camera_blocks, ratios, soften, translations


def test_full_schur_and_floor():
    rng = np.random.default_rng(42)
    n, m = 100, 21
    J = rng.normal(size=(n, 3, 6))
    z = rng.normal(size=(n, 3, 1))
    ix = rng.integers(m, size=n)
    prior = rng.random(m)
    q = rng.random(n)
    hard = (q >= 0.85).astype(float)
    inputs = list(map(torch.from_numpy, [J, z, ix, prior]))

    def calc(weights):
        return camera_blocks(*inputs, torch.tensor(np.array(weights))).numpy()

    H = calc([q, hard])
    for S, w in zip(translations(H), [q, hard]):
        X = np.concatenate([J, np.eye(m)[ix, None, :] * z], axis=2).reshape(n * 3, -1)
        full = np.einsum("ij,ik,i->jk", X, X, w.repeat(3))
        full[6:, 6:] += np.diag(prior + 1e-4)
        control = full[:3, :3] - full[:3, 3:] @ np.linalg.solve(
            full[3:, 3:], full[3:, :3]
        )
        np.testing.assert_allclose(S, control, atol=1.0e-9)
    alpha = soften(ratios(H)[0])
    assert 0 < alpha < 1
    assert ratios(calc([q, hard + alpha * (q - hard)]))[0] >= 0.90 - 1.0e-9


def test_direction_not_mass_and_basis_invariance():
    A = np.diag([100, 100, 10, 1, 1, 1])
    B = np.diag([100, 100, 1, 1, 1, 1])
    assert np.trace(B) / np.trace(A) > 0.9
    np.testing.assert_allclose(ratios(np.stack([A, B])), [0.1])
    U = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    T = np.kron(np.eye(2), U)
    np.testing.assert_allclose(ratios(T.T @ np.stack([A, B]) @ T), [0.1])
    assert soften(0.91) == 0 and soften(None) == 1
    assert ratios(np.zeros((2, 6, 6))) is None


def test_runtime_weights_energy_and_independent_control():
    from types import SimpleNamespace

    from .geometry_gate import attach_geometry

    # Nine x, y or rotation-only observations and one for z.
    # Dropping z saves almost all scalar mass yet leaves a null direction.
    n = 21
    G = torch.Generator().manual_seed(7)
    j = torch.randn((1, n, 3, 6), generator=G)
    j[0, 1:, :, 2] = 0
    z = torch.zeros((1, n, 3, 1))
    u = torch.ones(n)
    v = torch.arange(n)
    res = torch.randn((1, n, 3, 1), generator=G)

    def make():
        return SimpleNamespace(
            o=SimpleNamespace(covariance_px2=None),
            membership=u.clone(),
            ii=torch.zeros_like(v),
            jj=torch.ones_like(v),
            kk=v,
            pixel_support=u.bool(),
            slam=SimpleNamespace(dprior_=u, dprior_w_=u),
            nu=4.0,
            dims=3 * u,
            birth=lambda ids, d, p, prec: u,
            rows=lambda *a: (res, -j, j, z, torch.ones_like(res)),
        )

    def quality(*args):
        return torch.cat([torch.tensor([0.6]), u[1:]])

    for method in ("geometry", "mass"):
        m = make()
        trace = []
        attach_geometry(m, method, quality, trace)
        weights = m.rows(
            None, torch.zeros((1, n, 3, 1, 1)), None, None, None, None, None, None
        )[-1]
        assert trace[0][2] > 0.9
        assert abs(trace[0][1]) < 1e-8
        target = u.clone()
        target[0] = 0.54 if method == "geometry" else 0
        torch.testing.assert_close(m.membership, target)
        torch.testing.assert_close(weights[0, :, 0, 0], target)
        expected = (
            (3.5 * torch.log1p(res[0, :, :, 0].square().sum(-1) / 4) * target)
            .double()
            .sum()
        )
        assert abs(m.data_cost - float(expected)) < 1e-5


def test_sparse_gate_counts_and_handoff():
    from types import SimpleNamespace

    from .geometry_gate import attach_geometry, should_check

    assert not should_check(0, 0)
    assert not should_check(11, 1)
    assert should_check(10, 1) and should_check(11, 2)
    n = 21
    m = SimpleNamespace(
        o=SimpleNamespace(covariance_px2=None),
        membership=torch.ones(n),
        ii=torch.zeros(n, dtype=torch.long),
        jj=torch.ones(n, dtype=torch.long),
        kk=torch.arange(n),
        raw=torch.ones(n, 2),
        rows=lambda *args: "original",
    )
    trace = []
    q = torch.full((n,), 0.95)
    q[0] = 0.4
    attach_geometry(m, "sparse", lambda *args: q, trace)
    assert m.rows(*([None] * 8)) == "original"
    assert trace == [(1, None, None, 1.0)]
    torch.testing.assert_close(m.membership, q)
