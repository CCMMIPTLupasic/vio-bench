import numpy as np
import pytest
from short_factor import factor


def test_length_derivative():
    rng = np.random.default_rng(13)
    p = rng.normal(size=(10, 3))
    obs = rng.uniform(0.1, 2.0, size=(9, 2))
    obs[1] = 0.0
    cost, r, A = factor(p, obs)
    v = rng.normal(size=(9, 6))
    shift = np.vstack([np.zeros(3), v[:, :3]]) * 1.0e-6
    numeric = (factor(p + shift, obs)[0] - factor(p - shift, obs)[0]) / 2.0e-6
    assert numeric == pytest.approx(r @ A @ np.r_[v.ravel(), np.zeros(3)], abs=1.0e-7)


from long_graph import NAMES
from rolling import solve
from tools.native_joint.short_scale import LengthTerms
import torch


@pytest.mark.parametrize("route", NAMES)
def test_prefix(route):
    name = "test_" + route
    a = dict(np.load(f"inputs/{name}.npz"))
    for tag in ("", "fresh_"):
        older = dict(np.load(f"inputs/{tag + route}.npz"))
        assert not np.intersect1d(a["time"], older["time"]).size
    del a["gt"]
    a["time"] = a["time"][:24]
    live = a["stamps"] <= a["time"][-1]
    a["stamps"] = a["stamps"][live]
    a["rates"] = a["rates"][live]
    a["cal"] = np.load(f"measurements/{name}_cal.npy")[:23]
    p, _, _ = solve(name, a, "base+cal", 2, last=14)
    full = np.load(f"paths/{name}_base+cal_2.npy")
    np.testing.assert_allclose(p[:16], full[:16], atol=1.0e-9, rtol=0.0)


class CameraPoses:
    def __init__(self, centres):
        self.centres = centres

    def __getitem__(self, key):
        return CameraPoses(self.centres[key])

    def inv(self):
        return self

    def matrix(self):
        T = torch.eye(4, dtype=torch.float64).repeat(1, len(self.centres[0]), 1, 1)
        T[0, :, :3, 3] = self.centres[0]
        return T


@pytest.mark.parametrize("route", NAMES)
def test_native_terms(route):
    n = "test_" + route
    obs = np.load(f"measurements/{n}_cal.npy")
    path = np.load(f"paths/{n}_base_2.npy")
    for k in range(0, 31, 2):
        p = path[k : k + 10]
        z = obs[k : k + 9]
        cost, res, A = factor(p, z)
        terms = LengthTerms(0, 1, 9, z.tolist())
        poses = CameraPoses(torch.tensor(p[None]))
        J, r = terms.evaluate(poses, system=True)
        assert cost == pytest.approx(terms.evaluate(poses).item(), abs=1.0e-8)
        np.testing.assert_allclose(res, r.numpy(), atol=1.0e-9)
        np.testing.assert_allclose(A[:, :-3], -J.numpy(), atol=1.0e-9)
