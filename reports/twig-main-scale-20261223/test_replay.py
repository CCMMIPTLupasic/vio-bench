from pathlib import Path
import numpy as np
import pytest
from observer import NAMES, get, run
from summary import compare, read
from rolling import solve


@pytest.mark.parametrize("n", NAMES)
def test_observer(n):
    x, obs, tuning, updates = get(n)
    base = np.load(f"paths/{n}_base.npy")
    np.testing.assert_allclose(x.pop("live"), base, atol=1.0e-6, rtol=0.0)
    del x["gt"]
    x["cal"] = np.load(f"paths/{n}_cal_anchors.npy")
    full = run(x, obs, tuning, updates, "cal", limit=125)
    for k in ("stamps", "rates", "acc"):
        x[k] = (
            x[k][: (x["stamps"] <= x["native"][84, 0]).sum()]
            if k == "stamps"
            else x[k][: len(x["stamps"])]
        )
    x["cal"] = x["cal"][:84]
    part = run(
        x,
        {k: v for k, v in obs.items() if k + 2 <= 84},
        tuning,
        updates,
        "cal",
        limit=85,
    )
    np.testing.assert_allclose(part, full[: len(part)], atol=1.0e-7, rtol=0.0)
    assert len(part) > 40


@pytest.mark.parametrize("name", [s.stem for s in sorted(Path("inputs").glob("*.npz"))])
def test_graph(name):
    a = dict(np.load(f"inputs/{name}.npz"))
    del a["gt"]
    a["time"] = a["time"][:20]
    a["cal"] = a["cal"][:19]
    if "visual" in a:
        a["visual"] = a["visual"][:20]
    mask = a["stamps"] <= a["time"][-1]
    a["rates"] = a["rates"][mask]
    a["stamps"] = a["stamps"][mask]
    p, c, _, _ = solve(name, a, "base+cal", 2, last=10)
    path = dict(np.load(f"paths/{name}_base+cal_2.npz"))
    np.testing.assert_allclose(p[:12], path["p"][:12], atol=1.0e-8, rtol=0.0)
    np.testing.assert_allclose(c[:12], path["cam"][:12], atol=1.0e-8, rtol=0.0)


def test_support():
    assert len(read("observer")) == 9 and len(read("graph")) == 64
    for _, a, b in compare(read("observer"), "route", "base", "cal"):
        assert a["sha"] == b["sha"] and a["used"] == b["used"]
    for i in ("2", "8"):
        for _, a, b in compare(
            [r for r in read("graph") if r["iterations"] == i],
            "name",
            "base",
            "base+cal",
        ):
            assert a["obs"] == b["obs"]
