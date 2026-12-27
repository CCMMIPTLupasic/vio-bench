import numpy as np
import torch

from forecast import history, update_vector
from hook import fresh_cov
from local_probe import variants


def test_same_point_and_source_strata():
    C = torch.eye(2).repeat(9, 1, 1)
    C[0, 0, 0] = 5
    C[1, 0, 0] = 9
    C[2, 0, 0] = 21
    counts = torch.tensor([2, 2, 2, 1, 1, 1, 1, 1, 1])
    kk = torch.tensor([4, 3, 7, 3, 4, 7, 9, 10, 4])
    ii = torch.tensor([5, 5, 7, 5, 5, 7, 3, 5, 5])
    jj = torch.tensor([8, 8, 8, 10, 10, 10, 10, 10, 9])
    valid = torch.ones(9, dtype=torch.bool)
    for shuffle, values in [(False, [5, 3, 11]), (True, [3, 5, 11])]:
        D, n, m = fresh_cov(kk, ii, jj, counts, C, valid, shuffle)
        assert n == 5 and m == 3
        assert torch.equal(D[:3], C[:3]) and torch.equal(D[6:], C[6:])
        assert torch.equal(
            D[3:6], torch.eye(2)[None] * torch.tensor(values)[:, None, None]
        )
    valid[0] = False
    assert fresh_cov(kk, ii, jj, counts, C, valid)[2] == 2
    assert C[4, 0, 0] == 1


def test_no_future():
    track = {
        2: [(2, np.array([1.0, 1.0])), (4, np.array([1.0, 3.0]))],
        4: [(4, np.zeros(2))],
    }
    assert history(track, 4, 3) == (0, 0)
    assert history(track, 4, 4) == (1, 0.25)
    np.testing.assert_array_equal(update_vector(track, 4), [0, 2])
    track[2].append((6, np.array([1e4, 0.0])))
    assert history(track, 4, 4) == (1, 0.25)


def test_equal_trace_controls():
    rng = np.random.default_rng(42)
    B = rng.normal(size=(25, 2, 2))
    C = B @ B.transpose(0, 2, 1)
    vals = variants(C, np.ones(len(C)), rng)
    for k in ("rotated", "isotropic"):
        np.testing.assert_allclose(
            np.trace(vals[k][0], axis1=1, axis2=2), np.trace(C, axis1=1, axis2=2)
        )
    np.testing.assert_allclose(np.sort(vals["shuffle"][0], axis=0), np.sort(C, axis=0))
