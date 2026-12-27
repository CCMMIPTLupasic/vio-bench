import numpy as np
import pytest
from model import setup, motion, project, triangulate, transport, neighbors, estimates
from risk import risk


def example():
    q = np.tile([0.12, -0.1, 1.0], (2, 4, 1))
    h = np.tile(
        np.arange(1, 5)[None, :, None] * np.array([0.002, 0.0005, -0.01]), (2, 1, 1)
    )
    return q, h, np.array([4.0, 7.0])


def test_depth_roundtrip():
    q, h, d = example()
    y = project(q, h, d, 529.0)
    np.testing.assert_allclose(triangulate(q, h, y, 529.0), d)
    z = q[:, :, 2] + h[:, :, 2] * d[:, None]
    np.testing.assert_allclose(
        transport(d[:, None] / z, q[:, :, 2], h[:, :, 2]), np.tile(d[:, None], (1, 4))
    )


def test_equivalent_residuals():
    q, h, d = example()
    true = project(q, h, d, 529.0)
    shifted = project(q, h, d + 1, 529.0)
    observed = true + 0.2
    np.testing.assert_allclose(observed - shifted, observed + (true - shifted) - true)


def test_central_excluded():
    p = np.array(
        [[0, 0, 0, 0, 1]]
        + [[0, x, y, 0, 0] for x in [-20.0, 0.0, 20.0] for y in [-20.0, 0.0, 20.0]]
    )
    d = 6 + 0.1 * p[:, 1] + 0.05 * p[:, 2]
    d[0] = 100.0
    d[5] = 77.0
    values, count = neighbors(p, np.array([0]), d, d)
    np.testing.assert_allclose(values, 6.0, atol=1.0e-7)
    assert count[0] == 8


@pytest.mark.parametrize("name", ["m3ed-first", "spot_easy-second", "sand-first"])
def test_prefix(name):
    z = dict(np.load("inputs/" + name + ".npz"))
    a = setup(z, 4)
    t = 44
    valid = z["obs"][:, 1] <= t
    use = z["stamps"] <= z["time"][t]
    short = dict(
        z,
        time=z["time"][: t + 1],
        rates=z["rates"][use],
        stamps=z["stamps"][use],
        short=z["short"][: z["cuts"][t]],
        cuts=z["cuts"][: t + 1],
        obs=z["obs"][valid],
        repeat=z["repeat"][valid],
    )
    short["points"] = z["points"].copy()
    short["points"][z["points"][:, 0] > t, 3] = 99.0
    b = setup(short, 4)
    ids = z["points"][a["ids"], 0] + 4 <= t
    np.testing.assert_array_equal(a["ids"][ids], b["ids"])
    for k in ["plane", "short", "rep", "y", "q", "h"]:
        np.testing.assert_allclose(a[k][ids], b[k], atol=1.0e-9, rtol=0, equal_nan=True)
    for k, v in estimates(a).items():
        np.testing.assert_allclose(
            v[ids], estimates(b)[k], atol=1.0e-9, rtol=0, equal_nan=True
        )


def test_no_truth_in_risk():
    z = dict(np.load("calc/m3ed-first2.npz"))
    scores = risk(z)
    clean = {k: v for k, v in z.items() if not k.startswith("e_") and k != "truth"}
    for k, v in risk(clean).items():
        np.testing.assert_array_equal(scores[k], v)


def test_adjacency():
    from pathlib import Path

    files = [f for f in Path("inputs").glob("*.npz") if "_truth" not in f.stem]
    assert len(files) == 34
    for f in files:
        z = dict(np.load(f))
        assert not {"gt", "patch", "truth"}.intersection(z)
        assert z["offset"] == (0 if f.stem.startswith("spot") else 1.5)
        np.testing.assert_allclose(np.diff(z["time"]), 0.12, atol=1e-8)
        ids, t = z["obs"][:, :2].astype(int).T
        assert np.all(t > z["points"][ids, 0])
        assert len(z["short"]) == z["cuts"][-1]
