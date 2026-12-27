import numpy as np
import pytest
from long_graph import NAMES
from rolling import solve, window
from stats import read


def test_same_baseline():
    reference = {
        (r["route"], r["mode"]): r for r in read("reference") if r["steps"] == "2"
    }
    checked = set()
    for r in read("screen"):
        if r["mode"] in ("base", "early_stereo"):
            key = (r["route"], r["mode"])
            ref = reference[key]
            for metric in ("ape", "p95", "scale2", "rpe"):
                assert float(r[metric]) == pytest.approx(float(ref[metric]), abs=1e-8)
            checked.add(key)
    assert len(checked) == 12


@pytest.mark.parametrize("route", NAMES)
def test_heldout_and_observations(route):
    fresh = "fresh_" + route
    a, b = [np.load(f"inputs/{n}.npz") for n in (route, fresh)]
    assert not np.intersect1d(a["time"], b["time"]).size
    assert b["offset"] == a["offset"] == (0 if route.startswith("spot") else 1.5)
    assert len(b["time"]) == 40
    np.testing.assert_allclose(np.diff(b["time"]), 0.12, atol=1.0e-6)
    for steps in ("2", "8"):
        rows = [r for r in read("fresh") if r["route"] == fresh and r["steps"] == steps]
        assert {r["mode"] for r in rows} >= {"base", "early_stereo", "quarter"}
        assert len({r["observations"] for r in rows}) == 1
        assert int(rows[0]["observations"]) > 0


@pytest.mark.parametrize("route", NAMES)
def test_publish_without_reference_or_future(route):
    n = "fresh_" + route
    a = dict(np.load(f"inputs/{n}.npz"))
    end = 14
    del a["gt"]
    a["time"] = a["time"][: end + 10]
    ix = a["stamps"] <= a["time"][-1]
    for key in ("rates", "stamps"):
        a[key] = a[key][ix]
    p, _, _ = solve(n, a, "native", 2, last=end)
    full = np.load(f"paths/{n}_native_2.npy")
    np.testing.assert_allclose(p[: end + 2], full[: end + 2], atol=1.0e-9, rtol=0.0)


@pytest.mark.parametrize("route", NAMES)
def test_native_matches_preweighted(route):
    for n, steps in [(route, 2), ("fresh_" + route, 2), ("fresh_" + route, 8)]:
        expected = np.load(f"paths/{n}_quarter_{steps}.npy")
        actual = np.load(f"paths/{n}_native_{steps}.npy")
        np.testing.assert_array_equal(actual, expected)
    g = window(route, dict(np.load(f"inputs/{route}.npz")), 0)
    assert "early_stereo_precision_ratio" not in g.model("base").summary
    assert g.model("early_stereo").summary["early_stereo_precision_ratio"] == 0.5
    assert g.model("native").summary["early_stereo_precision_ratio"] == 0.25
