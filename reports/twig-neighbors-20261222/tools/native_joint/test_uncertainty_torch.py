import numpy as np
import torch
from tools.native_joint.uncertainty import conditional_whitener, student_t
from tools.native_joint.uncertainty_torch import (
    conditional_whitener_torch,
    student_t_torch,
)


def test_tensor_whitening_and_nll_match_reference_with_missing_depth():
    rng = np.random.default_rng(42)
    n = 100
    A = rng.normal(size=(n, 2, 2))
    C = np.einsum("nij,nkj->nik", A, A) + np.eye(2)
    g = rng.normal(size=(n, 2)) * 0.02
    p = rng.uniform(100, 1000, n)
    p[::5] = 0
    extra = np.full(n, 0.0001)
    g[::5] = np.nan
    W = conditional_whitener(C, g, p, extra)
    tW = conditional_whitener_torch(*[torch.as_tensor(x) for x in [C, g, p, extra]])
    assert np.allclose(tW.numpy(), W, rtol=1e-12, atol=1e-12)
    r = rng.normal(size=(n, 3))
    r[p == 0, 2] = 0
    d = np.where(p > 0, 3, 2)
    cost, w = student_t(r, d)
    tcost, tw = student_t_torch(torch.as_tensor(r), torch.as_tensor(d))
    assert np.allclose(tcost.numpy(), cost, rtol=1e-12)
    assert np.allclose(tw.numpy(), w, rtol=1e-12)


def test_large_native_batch_whitening_matches_reference_without_dense_batch_solver():
    rng = np.random.default_rng(42)
    n = 19000
    A = rng.normal(size=(n, 2, 2))
    C = np.einsum("nij,nkj->nik", A, A) + np.eye(2)
    g = rng.normal(size=(n, 2)) * 0.02
    p = np.full(n, 10000.0)
    extra = np.zeros(n)
    actual = conditional_whitener_torch(*[torch.as_tensor(x) for x in [C, g, p, extra]])
    assert np.allclose(
        actual.numpy(), conditional_whitener(C, g, p, extra), rtol=1e-12, atol=1e-12
    )
