import csv

import numpy as np
import pytest

from evaluate import train_predict
from innovation import NAMES, motion, predict, project, update, weight
from transfer import Graph, weights


@pytest.mark.parametrize("name", NAMES)
def test_prefix(name):
    with np.load(f"inputs/{name}.npz") as raw:
        a = dict(raw)
    full = predict(a)
    for end in (19, 53):
        b = a.copy()
        b["time"] = a["time"][: end + 1]
        earlier = a["stamps"] <= b["time"][-1]
        for k in ["rates", "stamps"]:
            b[k] = a[k][earlier]
        for k in ["ct", "lk", "revision"]:
            b[k] = a[k].copy()
            b[k][a["source"][:, None] + np.arange(1, 10, 2) > end] = np.nan
        b["disparity"] = a["disparity"].copy()
        b["disparity"][a["source"] > end] = 0
        prefix = predict(b)
        for k in full:
            np.testing.assert_allclose(
                prefix[k], full[k][full["t"] <= end], rtol=0.0, atol=1.0e-10
            )


def test_motion_exclusion_and_projection():
    rng = np.random.default_rng(42)
    x = np.c_[rng.uniform(-0.45, 0.45, (80, 2)), np.ones(80)]
    d = rng.uniform(3.0, 10.0, 80)
    f = np.array([330.0, 325.0])
    c = np.array([320.0, 200.0])
    v = np.tile([0.01, -0.001, 0.02], (80, 1))
    y, j, z = project(x, v, d, f, c)
    deriv = (
        project(x, v, d + 1.0e-5, f, c)[0] - project(x, v, d - 1.0e-5, f, c)[0]
    ) / 2.0e-5
    np.testing.assert_allclose(deriv, j, atol=1.0e-7)
    before = motion(x, y, d, f, c, np.arange(80))
    np.testing.assert_allclose(before[0], v, atol=1.0e-8)
    y[0] += 500
    after = motion(x, y, d, f, c, np.arange(80))
    for u, w in zip(before, after):
        np.testing.assert_allclose(u[0], w[0], rtol=0.0, atol=1.0e-12)


def test_update_and_controls():
    d = np.array([5.0, 5.0])
    p = np.full(2, 4.0)
    z, prec = update(d, p, np.array([1.0, -1.0]), np.zeros(2), np.full(2, 2.0), False)
    np.testing.assert_allclose(z, [5.25, 4.75])
    np.testing.assert_allclose(prec, 8)
    for mode in ("constant", "reverse"):
        assert sum(weight(mode, k) for k in range(4)) == pytest.approx(
            sum(weight("taper", k) for k in range(4))
        )


def test_training_ignores_test_labels():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(100, 3))
    y = rng.random(100) > 0.5
    train = np.arange(100) < 80
    p = train_predict(X, y, train, ~train, np.ones(100))
    y[~train] = ~y[~train]
    np.testing.assert_array_equal(p, train_predict(X, y, train, ~train, np.ones(100)))


@pytest.mark.parametrize("name", NAMES)
def test_ba_support(name):
    a = dict(np.load("graph_inputs/" + name + ".npz"))
    g = Graph(a)
    q = dict(np.load("predictions/" + name + "_all.npz"))
    w, ok = weights(a, g, q, "center")
    shuffle, sel = weights(a, g, q, "shuffle")
    np.testing.assert_array_equal(ok, sel)
    assert np.all(w[~ok] == 1.0) and np.all(w > 0.0)
    group = g.i * len(g.time) + g.j
    for edge in np.unique(group[ok]):
        ix = ok & (group == edge)
        assert w[ix].mean() == pytest.approx(1.0)
        np.testing.assert_allclose(np.sort(w[ix]), np.sort(shuffle[ix]))


def test_graph_replay():
    with open("reference.csv") as f:
        ref = list(csv.DictReader(f))
    with open("transfer.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(NAMES) * 7 * 2
    for r in ref:
        matching = [
            a for a in rows if a["route"] == r["route"] and a["limit"] == r["limit"]
        ]
        assert len({(a["eligible"], a["n"]) for a in matching}) == 1
        b = next(a for a in matching if a["model"] == "base")
        for k in ["ape", "scale2"]:
            assert float(b[k]) == pytest.approx(float(r[k]), abs=1.0e-5)
