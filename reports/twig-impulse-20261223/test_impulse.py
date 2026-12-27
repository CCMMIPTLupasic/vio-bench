import numpy as np
import pytest
from impulse import Forecast, choose, norm
from pipeline import NAMES
from memory import simulate


@pytest.mark.parametrize("name", NAMES)
def test_truncated(name):
    z = dict(np.load("inputs/" + name + "_imu.npz"))
    k = dict(np.load("bank/" + name + ".npz"))
    f = Forecast(z, k["winner"])
    for b in [180, 295, 752]:
        i = b + 13
        t = z["ts"][: i + 2]
        use = z["stamps"] < t[-1]
        cut = dict(z, ts=t, **{key: z[key][use] for key in ["acc", "rates", "stamps"]})
        w = k["winner"][: i + 1].copy()
        w[b:] = np.nan
        early = Forecast(cut, w)
        for method in ["trend", "consistent"]:

            def predict(obj):
                return obj.predict(b, i, obj.anchor(b), getattr(obj, method)(b))

            assert np.isfinite(predict(f)).all()
            np.testing.assert_allclose(predict(early), predict(f), rtol=0, atol=1.0e-10)
    r = simulate(f, k, 20, 190, "imu_safe", drifting=2)
    cut = dict(z, ts=z["ts"][:191])
    use = z["stamps"] < cut["ts"][-1]
    cut.update({key: z[key][use] for key in ["acc", "rates", "stamps"]})
    p = simulate(
        Forecast(cut, k["winner"][:190]),
        {key: v[:190] for key, v in k.items()},
        20,
        190,
        "imu_safe",
        drifting=2,
    )
    assert [a["pick"] for a in r] == [a["pick"] for a in p]
    np.testing.assert_allclose(
        [a["pred"] for a in r], [a["pred"] for a in p], rtol=0, atol=1.0e-10
    )


@pytest.mark.parametrize("yaw", [0.0, 0.35])
def test_known_acceleration(yaw):
    # Constant acceleration and yaw, with an offset antenna and nonuniform times.
    ts = np.cumsum(np.r_[0, np.tile([0.08, 0.12], 50)])
    s = np.arange(0, ts[-1], 0.005)
    arm = np.array([0.3, -0.4, 0.15])

    def rotate(t, vec):
        c = np.cos(yaw * t)
        d = np.sin(yaw * t)
        x, y, z = vec
        return np.stack((c * x - d * y, d * x + c * y, np.zeros_like(c) + z), axis=-1)

    z = dict(
        ts=ts,
        start=0,
        T=np.eye(4),
        stamps=s,
        lever=arm,
        rates=np.tile([0, 0, yaw], (len(s), 1)),
        acc=rotate(-s - 0.0025, [0.9, -0.35, 9.81]),
    )
    p = (
        ts[:, None] * [1.0, 2.0, 0.0]
        + 0.5 * ts[:, None] ** 2 * [0.9, -0.35, 0.0]
        + rotate(ts, arm)
    )
    true = np.array([rotate(-t, -d) for t, d in zip(ts[1:], np.diff(p, axis=0))])
    f = Forecast(z, true)
    np.testing.assert_allclose(
        f.predict(70, 87, f.anchor(70))[1], true[87], atol=1e-8, rtol=0
    )
    assert norm(f.predict(70, 87, f.anchor(70))[0] - true[87]) > 0.1


def test_ambiguous():
    assert choose(np.zeros((2, 3)), np.ones(2, bool), np.zeros(3)) == -1


def test_missing_steps_not_used():
    n = "winter"
    z = dict(np.load("inputs/" + n + "_imu.npz"))
    k = dict(np.load("bank/" + n + ".npz"))

    def trial():
        f = Forecast(z, k["winner"])
        return simulate(f, k, 740, 759, "imu_safe", 10, missing=True, drifting=2)

    r = trial()
    k["winner"][740:750] = 100.0
    k["x"][740:750] = 100.0
    p = trial()
    np.testing.assert_allclose([a["pred"] for a in p], [a["pred"] for a in r])
    assert all(a["pick"] == -1 for a in p[:10])
    assert p[10]["pick"] >= 0
