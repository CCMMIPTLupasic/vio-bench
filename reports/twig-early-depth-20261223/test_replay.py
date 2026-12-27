import numpy as np
import pytest

from production import NAMES, Graph, load
from rolling import solve
from stats import read


def test_full_derivative():
    g = Graph(load("m3ed"))
    rng = np.random.default_rng(42)
    x = g.x0 + rng.normal(size=g.n) * 0.0001
    v = rng.normal(size=g.n) * 0.1
    e, A, B, D, z = g.project(x)
    h = 1.0e-6
    numeric = (g.project(x - h * v, False)[0] - g.project(x + h * v, False)[0]) / (
        2 * h
    )
    pred = (g.sparse(np.dstack((A, B, D))) @ v).reshape(-1, 3)
    np.testing.assert_allclose(pred[g.use], numeric[g.use], rtol=1.0e-6, atol=1.0e-6)
    for mode in ("base", "early_stereo"):
        m = g.model(mode)
        r, J, w, pr = g.linearize(m, x)
        direction = -np.sum(w.ravel() * r.ravel() * (J @ v))
        direction += np.sum((g.G @ x[: g.np]) * (g.G @ v[: g.np]))
        direction += np.sum(pr * (x[g.np :] - g.rho) * v[g.np :])
        assert direction == pytest.approx(
            (g.energy(m, x + h * v) - g.energy(m, x - h * v)) / (2 * h), rel=1.0e-5
        )


@pytest.mark.parametrize("name", NAMES)
def test_published_prefix(name):
    a = load(name)
    end = 20
    a["time"] = a["time"][: end + 10]
    ix = a["stamps"] <= a["time"][-1]
    a["rates"] = a["rates"][ix]
    a["stamps"] = a["stamps"][ix]
    del a["gt"]
    p, _, _ = solve(name, a, "early_stereo", 2, last=end)
    full = np.load(f"paths/{name}_rolling_early_stereo_2.npy")
    np.testing.assert_allclose(p[: end + 2], full[: end + 2], atol=1.0e-9, rtol=0.0)


def test_obs_match_and_weight_transfer():
    rolling = read("rolling")
    for n in NAMES:
        for t in (2, 8):
            rows = [r for r in rolling if r["route"] == n and r["steps"] == str(t)]
            assert len(rows) == 2 and len({r["observations"] for r in rows}) == 1
    tests = read("production")
    for file, key, model in [
        ("results", "0", "base"),
        ("adjacent", "near_half", "early_stereo"),
    ]:
        for r in read(file):
            if r.get("frames", r.get("rule")) != key:
                continue
            b = next(
                u
                for u in tests
                if u["route"] == r["route"]
                and u["limit"] == r["limit"]
                and u["frames"] == model
            )
            assert float(r["ape"]) == pytest.approx(float(b["ape"]), abs=1.0e-5)
