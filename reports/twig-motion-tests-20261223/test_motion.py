from pipeline import *
from stats import read, num
import pytest


def simulated(k):
    rng = np.random.default_rng(42)
    K = np.array([[250.0, 0, 320], [0, 250, 200], [0, 0, 1.0]])
    u = rng.uniform([30.0, 40.0], [600.0, 350.0], (320, 2))
    rho = rng.uniform(0.25, 0.55, len(u))
    t = np.zeros((len(u), 3))
    if k == 2:
        t[::2, 2] = -0.24
    r = np.c_[(u - K[:2, 2]) / 250, np.ones(len(u))] + t * rho[:, None]
    v = r[:, :2] / r[:, 2:] * 250 + K[:2, 2] + rng.normal(0, 0.15, (len(u), 2))
    return np.c_[u, v, rho], K


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("seed", [17, 3, 41])
def test_known_modes(k, seed):
    o, K = simulated(k)
    g = fit(o, K, np.eye(3), 29.45, seed, True)
    assert len(g.t) == k
    np.testing.assert_allclose(np.sort(norm(g.t)), [0.0, 0.24][:k], atol=0.005)
    ids = (o[:, :2] // 16) @ [1, 64]
    assert not np.intersect1d(ids[g.train], ids[~g.train]).size


@pytest.mark.parametrize("n", NAMES)
def test_no_future(n):
    a = load(n)
    assert "truth" not in a
    hist = np.load("velocity/" + n + "_individual.npy")
    for i in [125, 450, 765]:
        o = pair(a, i)
        h = prior(a, hist, i)
        h0 = prior({"dt": a["dt"][: i + 1], "R": a["R"][: i + 1]}, hist[:i], i)
        if h is None:
            assert h0 is None
        else:
            np.testing.assert_allclose(h, h0)
        if len(o) > 30:
            _, rec = decide(a, i, n, o, h, keep=True)
            if rec is not None:
                rows = [
                    r
                    for r in read("velocity/" + n + "_17")
                    if r["rule"] == "individual" and int(r["i"]) == i
                ]
                assert len(rows) == 1 and rows[0]["status"] == rec["status"]
                np.testing.assert_allclose(
                    rec["estimate"], float(rows[0]["estimate"]), equal_nan=True
                )


def test_no_proposals():
    o, K = simulated(2)
    assert fit(o[:15], K, np.eye(3), 29.45) is None


def test_full_consistency():
    rows = read("audit")
    for n in NAMES:
        before = [r for r in read("full") if r["route"] == n]
        after = [
            r
            for r in rows
            if r["route"] == n and r["seed"] == "17" and r["rule"] == "both"
        ]
        np.testing.assert_allclose(
            num(before, "updated"), num(after, "estimate"), equal_nan=True
        )


def test_shadow_controls():
    for name in ("stress", "stress_individual"):
        rows = read(name)
        for key, k in [
            ("shadow_both", 0),
            ("shadow_stale", 60),
            ("stop", 60),
            ("scramble", 0),
        ]:
            x = [r for r in rows if r["case"] == key]
            assert len(x) == 60 and sum(r["status"] == "ok" for r in x) == k
