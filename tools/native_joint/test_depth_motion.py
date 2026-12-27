import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from .depth_motion import DepthMotion, candidates, cloud


def test_direction_with_rotation():
    rng = np.random.default_rng(42)
    a = rng.uniform([-0.8, -0.4, 0.7], [0.8, 0.4, 2.4], (1200, 3))
    R = Rotation.from_rotvec([0.04, 0.02, -0.03]).as_matrix()
    d = np.array([0.12, -0.04, 0.32])
    b = np.einsum("ij,jk->ik", a - d, R)
    attrs = rng.uniform(0, 255, len(a)), rng.integers(0, 24, len(a))
    bank = candidates((a, *attrs), (b, *attrs), R)
    np.testing.assert_allclose(bank[bank[:, 3].argmax(), :3], d, atol=0.002)


def test_empty_depth():
    blank = cloud(np.zeros((12, 12), "B"), np.zeros((4, 4)), np.eye(3))
    b = candidates(blank, blank, np.eye(3))
    np.testing.assert_array_equal(
        DepthMotion().push(0, 1, np.eye(3), b)[1], np.zeros(12)
    )


def test_length_soft_and_missing():
    bank = np.array([[0, 0, d, 8.0] for d in (0.0, 0.1, 0.2, 0.3)])

    def step(length):
        return DepthMotion().push(0, 0.4, np.eye(3), bank, length)[1]

    np.testing.assert_equal(step(None), step((0.3, 0)))
    assert step(None)[2] < step((0.3, 20))[2] < 0.3


@pytest.mark.parametrize("lag", [0, 3])
def test_gaps_and_flush(lag):
    f = DepthMotion(lag)
    turn = Rotation.from_rotvec([0, 0.5, 0]).as_matrix()
    b = np.tile([0.0, 0.0, 0.3, 12.0], (4, 1))
    steps = []
    for i in range(24):
        r = f.push(i, i + 1, turn if i == 0 else np.eye(3), b if i == 0 else b * 0.0)
        assert (r is None) == (i < lag)
        if r is not None:
            assert r[0] == i - lag
            steps.append(r)
        assert len(f.steps) <= 4 + lag
    steps.extend(f.flush())
    assert len(steps) == 24 and not f.flush()
    np.testing.assert_allclose(steps[1][1][:3], turn.T @ b[0, :3], atol=1.0e-10)
    np.testing.assert_array_equal(steps[-1][1], np.zeros(12))
    with pytest.raises(ValueError):
        f.push(24, 25, np.eye(3), b)


def test_forward_prior_is_optional():
    from .depth_motion import forward_seed

    d = np.array([0.1, -0.2, 0.3])
    np.testing.assert_array_equal(forward_seed(d, (0.0, 0.0)), d)
    np.testing.assert_allclose(forward_seed(d, (0.5, 10.0)), [0.05, -0.1, 0.4])
