import numpy as np
from proposals import candidates
from votes import score


def test_two_translations():
    K = np.array([[300.0, 0, 320], [0, 300, 200], [0, 0, 1]])
    A = [np.array([0.01, 0.015, -0.15]), np.array([-0.02, 0.003, -0.006])]
    rng = np.random.default_rng(2026)
    parts = []
    for i, step in enumerate(A):
        xy = np.array(
            [
                [40 + x * 80, 40 + y * 80]
                for x in range(7)
                for y in range(4)
                if (x + y) % 2 == i
            ]
        )
        xy = np.repeat(xy, 6, 0) + rng.normal(0, 4, (6 * len(xy), 2))
        rho = rng.uniform(0.25, 0.55, len(xy))
        q = np.c_[(xy - [320, 200]) / 300, np.ones(len(xy))] + rho[:, None] * step
        parts.append(np.c_[xy, q[:, :2] / q[:, 2:] * 300 + [320, 200], rho])
    t, _ = candidates(np.vstack(parts), K, np.eye(3))
    assert len(t) == 2
    for v in A:
        assert np.min(np.linalg.norm(t - v, axis=1)) < 1e-7


def test_one_patch_not_enough():
    z = np.load("inputs/winter_769_10.npz")
    t, _ = candidates(z["ct"], z["K"], z["R"], side=1000)
    assert not len(t)


def test_cell_duplication():
    z = np.load("inputs/winter_805_10.npz")
    t, _ = candidates(z["short"], z["K"], z["R"])
    assert len(t) == 2
    o = z["ct"]
    cell = (o[:, :2] // 80).astype(int)
    copies = o[(cell == cell[0]).all(1)]

    def vote(obs):
        return score(obs, z["K"], z["R"], t, 80, 0)["majority"]

    np.testing.assert_array_equal(vote(o), vote(np.vstack([o] + [copies] * 10)))
