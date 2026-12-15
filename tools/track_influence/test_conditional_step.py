from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .conditional_step import (
    HeadCorrection,
    apply_time_deltas,
    normal_blocks,
    reliability,
    solve,
)


def test_conditional_schur_matches_dense_and_damping():
    rng = np.random.default_rng(42)
    n, m, N = 5, 11, 140
    i, j, k = rng.integers(-2, n, (2, N)).tolist() + [rng.integers(m, size=N)]
    i, j = np.array(i), np.array(j)
    w = rng.uniform(size=(N, 3, 1))
    w[:6] = 0
    a, b = rng.normal(size=(2, N, 3, 6))
    z, r = rng.normal(size=(2, N, 3, 1))
    J = np.zeros((N, 3, n * 3 + m))
    for ix in range(N):
        for p, t in [(a, i[ix]), (b, j[ix])]:
            if t >= 0:
                J[ix, :, 3 * t : 3 * t + 3] += p[ix, :, :3]
        J[ix, :, 3 * n + k[ix]] = z[ix, :, 0]
    prior = rng.uniform(size=m)
    error = rng.normal(size=m)
    H = np.einsum("nki,nkj->ij", J * w, J)
    v = np.einsum("nki,nk->i", J * w, r[..., 0])
    H[3 * n :, 3 * n :] += np.diag(prior + 1e-4)
    v[3 * n :] += prior * error
    rows = [torch.from_numpy(x)[None] for x in [r, a, b, z, w]]
    systems = normal_blocks(
        rows,
        *map(torch.from_numpy, [i, j, k]),
        n,
        m,
        torch.from_numpy(prior),
        torch.from_numpy(error),
    )
    R = Rotation.random(n, random_state=8).as_matrix()
    x = solve(systems, R)
    for name in ["fixed", "schur"]:
        dims = 3 * n if name == "fixed" else len(v)
        G = H[:dims, :dims].copy()
        G[: 3 * n, : 3 * n] += np.diag(
            10 + 1.0e-4 * systems[name][0].diagonal().numpy()
        )
        delta = np.linalg.solve(G, v[:dims])[: 3 * n].reshape(-1, 3)
        np.testing.assert_allclose(
            x[name], -np.einsum("nij,nj->ni", R, delta), atol=1.0e-10
        )


def test_increment_offsets_and_delays():
    p = np.array([[1.0, 0, 0], [4.0, 0, 0], [5.0, 0, 0], [3.0, 0, 0]])
    np.testing.assert_array_equal(apply_time_deltas(p, 7, 5, 6)[:, 0], [1, -2])
    np.testing.assert_array_equal(apply_time_deltas(p, 7, 5, 6, 2)[:, 0], [1, 3])
    np.testing.assert_array_equal(apply_time_deltas(p, 7, 5, 6, 4)[:, 0], [0, 0])


def test_pooling_aligned_with_origins_and_valid_revisions():
    ids = torch.tensor([40, 90])
    inv = torch.tensor([0, 1, 1, 0, 1])
    model = SimpleNamespace(
        o=SimpleNamespace(valid_revision_count=torch.tensor([2, 1, 2, 1, 2])),
        raw=torch.tensor([[1.0, 1.0], [1, 1], [1, 1], [1, 1], [0, 0]]),
        ii=torch.tensor([0, 2, 2, 0, 2]),
        jj=torch.tensor([1, 4, 2, 2, 3]),
    )
    C = torch.eye(2).repeat(5, 1, 1)
    C[0] *= 4
    C[2] *= 6
    C[4] *= 10
    torch.testing.assert_close(
        reliability(model, C, ids, inv), torch.tensor([0.625, 1.0, 1.0, 0.625, 1.0])
    )


def test_rebase_at_window_border():
    adjust = HeadCorrection()
    d = np.arange(45.0).reshape(15, 3)
    np.testing.assert_array_equal(adjust.step(d, 35, 34, 34, 8), np.zeros((1, 3)))
    np.testing.assert_array_equal(adjust.step(d, 37, 35, 36, 8), d[-2:] - d[-3])
    np.testing.assert_array_equal(adjust.step(d + 1000, 45, 43, 44, 8), d[-2:] - d[-9])
    np.testing.assert_array_equal(adjust.step(-d, 47, 45, 46, 8), -d[-2:] + d[-9])
    np.testing.assert_array_equal(adjust.step(d, 48, 47, 47, 8), -d[-1:] + d[-9])


def test_reject_short_graph():
    import pytest

    adjust = HeadCorrection()
    d = np.zeros((8, 3))
    adjust.step(d, 35, 34, 34, 8)
    with pytest.raises(ValueError):
        adjust.step(d, 37, 35, 36, 8)
