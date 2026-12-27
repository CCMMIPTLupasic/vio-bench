from itertools import product
import numpy as np
import pytest
from memory import run, step
from evaluate import load_modes
from anchor import forecast
from metric import aligned
from impulse import Forecast
from pipeline import load
from continuous import refine


def test_forward_backward_by_enumeration():
    rng = np.random.default_rng(16)
    u = rng.normal(size=(4, 2, 3)) * 0.22
    e = rng.uniform(size=(4, 2))
    h = rng.normal(size=(4, 3)) * 0.15
    a = dict(dv=np.zeros((4, 3)), v=u, E=e, base=np.zeros((4, 3)), h0=h, dt=np.ones(4))
    a["dv"][0] = np.nan
    pred = run(a, lag=2, share=0.5)
    marg = np.zeros((3, 2))
    for ids in product(range(2), repeat=3):
        prev = np.zeros(3)
        cost = 0
        for i, k in enumerate(ids, 1):
            v = u[i, k]
            cost += e[i, k] + sum(
                1.75 * np.log1p(np.sum((v - x) ** 2) / 0.25) for x in [prev, h[i]]
            )
            prev = v
        marg[np.arange(3), ids] += np.exp(-cost)
    np.testing.assert_allclose(
        pred["weights"][1:, :2], marg / marg.sum(1, keepdims=True), atol=1.0e-12
    )


@pytest.mark.parametrize("scene,cut", [("winter", 959), ("summer", 314), ("m3ed", 303)])
def test_stream(scene, cut):
    a = load_modes(scene)
    short = {key: y[:cut] for key, y in a.items()}
    for lag, greedy in [(0, False), (1, False), (3, False), (1, True)]:
        kw = dict(lag=lag, share=0.5, fallback=4.0, greedy=greedy)
        r = run(a, **kw)
        prefix = run(short, **kw)
        for key in r:
            np.testing.assert_allclose(
                r[key][: cut - lag], prefix[key][: cut - lag], atol=1.0e-12, rtol=0
            )
        valid = np.isfinite(a["dv"][:, 0])
        np.testing.assert_allclose(np.nansum(r["weights"][valid], axis=1), 1.0)
        assert np.isfinite(r["mean"][valid]).all()
    # Truncate raw IMU and camera time before rebuilding the extrapolation.
    z = dict(np.load("inputs/" + scene + "_imu.npz"))
    z["ts"] = z["ts"][: cut + 1]
    sel = z["stamps"] <= z["ts"][-1]
    for k in ["rates", "stamps", "acc"]:
        z[k] = z[k][sel]
    k = np.load("cache/" + scene + ".npz")
    f = Forecast(z, k["winner"][:cut])
    b = int(z["start"])
    np.testing.assert_allclose(
        np.einsum("nji,njk->nik", f.C[b + 1 :], f.C[b:-1]),
        load(scene)["R"][b:cut],
        atol=1e-8,
    )
    np.testing.assert_allclose(f.V, a["base"][:cut], atol=1.0e-11)
    g = None
    for i in range(cut):
        h = f.anchor(i)
        if h is not None and h[1] is not None:
            g = h[1]
        if g is not None:
            np.testing.assert_allclose(
                a["dv"][i],
                f.F[i] - f.F[i - 1] - g * (f.mid[i] - f.mid[i - 1]),
                atol=1.0e-10,
            )


def test_gap_preserves_modes():
    v = np.eye(3)[:2]
    w = np.array([0.6, 0.4])
    x, p, B = step(v, w, np.ones(3), [], [], 0.25)
    np.testing.assert_allclose(x, v + 1)
    np.testing.assert_allclose(p, w)
    np.testing.assert_allclose(B, np.eye(2))


def test_h0_does_not_read_current():
    a = load_modes("summer")
    h = forecast(a)
    a["base"][310:] += 50.0
    np.testing.assert_allclose(h[:311], forecast(a)[:311])


def test_alignment_preserves_scale():
    x = np.random.default_rng(11).normal(size=(66, 3))
    g = x[:, [1, 2, 0]] + 1
    np.testing.assert_allclose(aligned(x, g), g, atol=1e-10)
    assert np.linalg.norm(aligned(1.1 * x, g) - g) > 0.1


def test_quadratic_correction():
    a = load_modes("m3ed")
    h = forecast(a)
    b = refine(a, h)
    idx = np.isfinite(a["E"]) & np.isfinite(h[:, 0, None])
    assert np.all(b["E"][idx] >= a["E"][idx])
    for key in ["v", "E"]:
        assert np.isfinite(b[key][idx]).all()
