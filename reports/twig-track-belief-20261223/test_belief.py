import numpy as np
from belief import evidence, neighborhood, normalize, modes, infer
from pipeline import load
from future import predict_cross
from tree import predict


def test_missing_motion():
    assert modes(None, None, 0, -1) is None


def test_depth_and_direction():
    K = np.diag([200.0, 200.0, 1.0])
    o = np.array([[0, 0, 10, 0, 0.5], [0, 0, 0, 0, 0.5]])
    t = np.array([[0.1, 0, 0], [0, 0, 0]])
    p = normalize(evidence(o, K, np.eye(3), t, 30) * [0.45, 0.45, 0.1])
    assert p[0, 0] > 0.99 and p[1, 1] > 0.99
    np.testing.assert_allclose(p.sum(1), 1)
    np.testing.assert_allclose(
        evidence(o, K, np.eye(3), t, 30)[:, [1, 0, 2]],
        evidence(o, K, np.eye(3), t[::-1], 30),
    )


def test_near_copies_cannot_vote():
    prior = np.array([0.45, 0.45, 0.1])
    short = np.array([[0, 0], [2, 1], [50, 0]])
    p, count = neighborhood(
        np.array([[0, 0]]), short, np.tile([0, 1, 0], (3, 1)), prior
    )
    np.testing.assert_allclose(p[0], prior)
    assert count[0] == 0


def test_normalized():
    n = "winter"
    a = load(n)
    i = 767
    k = dict(np.load("bank/winter.npz"))
    pick = np.load("bank/winter_pick.npy")[i]
    t = modes(a, k, i, pick)
    o = np.load("inputs/winter_769_10.npz")["ct"]
    scores = infer(n, a, i, t, o)
    assert len(t) == 2 and scores["neighbors"].max() <= 4 + 1e-10
    for m, p in scores.items():
        if m == "neighbors":
            continue
        assert np.isfinite(p).all() and (p >= 0).all()
        np.testing.assert_allclose(p.sum(1), 1)


def test_transfer_does_not_read_heldout_targets():
    rows = [
        dict(
            clip=c, residual=float(i), survived=int(i % 3 != 0), useful=int(i % 3 == 1)
        )
        for c in ("straight", "bend")
        for i in range(40)
    ]
    u = predict_cross(rows, ["residual"])[0]
    for r in rows[:40]:
        r["useful"] = r["survived"] = 0
    # Only change the held-out fold, retain a few train examples for the opposite direction.
    rows[2]["survived"] = rows[2]["useful"] = 1
    v = predict_cross(rows, ["residual"])[0]
    np.testing.assert_array_equal(u[:40], v[:40])


def test_tree_prediction_without_gt_or_future(monkeypatch):
    features, d, _ = predict("straight")
    original = np.load

    def only_early(path, *args, **kwargs):
        if str(path) != "inputs/straight.npz":
            return original(path, *args, **kwargs)
        clone = {k: d[k] for k in d if k != "gt"}
        o = clone["obs"]
        clone["obs"] = o[o[:, 1] - clone["points"][o[:, 0].astype(int), 0] <= 1]
        return clone

    monkeypatch.setattr(np, "load", only_early)
    second, _, _ = predict("straight")
    assert features == second


def test_lidar_units():
    import csv

    with open("lidar.csv") as f:
        samples = list(csv.DictReader(f))
    assert all(1 < float(r["truth"]) < 40 for r in samples)
