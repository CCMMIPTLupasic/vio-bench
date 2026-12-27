import csv
import numpy as np
from trial import prepare, solve
from mixture import delayed
from fusion import vector_factor
from long_graph import rotations


def test_bounded_lookahead_and_no_gt():
    a = prepare("terra-344")
    a.pop("gt")
    t = a["time"]
    v = a["visual"]
    r = v[:-1].transpose(0, 2, 1) @ v[1:]
    bank = np.load("banks.npy")[86:117]
    for lag in (0, 3):
        full = delayed(bank, r, t, lag=lag, bridge=True)
        short = delayed(bank[:19], r[:19], t[:20], lag=lag, bridge=True)
        np.testing.assert_array_equal(short[: 19 - lag], full[: 19 - lag])
    a["time"] = t[:20]
    a["visual"] = v[:20]
    a["bridge"] = short
    p, V, *_ = solve("terra-344", a, "seedonly+bridge", 2, last=10)
    path = np.load("paths/terra-344_seedonly+bridge_transfer.npz")
    # 0,2,4,6 complete windows plus 3 frames of lookahead
    np.testing.assert_allclose(p[:8], path["p"][:8], atol=1.0e-10)
    np.testing.assert_allclose(V[:8], path["cam"][:8], atol=1.0e-10)


def test_vector_gradient():
    rng = np.random.default_rng(42)
    obs = prepare("terra-900")["smooth"][:5]
    x = rng.normal(size=30) * 0.1

    def objective(x):
        q = np.vstack((np.zeros(6), x.reshape(-1, 6)))
        R, L = rotations(q[:, 3:], np.tile(np.eye(3), (6, 1, 1)))
        return vector_factor(q[:, :3], R, L, obs)

    _, r, J = objective(x)
    h = 1.0e-6
    numeric = np.array(
        [
            (objective(x + e)[0] - objective(x - e)[0]) / (2 * h)
            for e in h * np.eye(len(x))
        ]
    )
    np.testing.assert_allclose(numeric, (J.T @ r)[:-3], rtol=1.0e-6, atol=2.0e-6)


def test_baseline_and_support():
    with open("transfer.csv") as stream:
        index = {(r["name"], r["mode"]): r for r in csv.DictReader(stream)}
    with open("prior.csv") as stream:
        for r in csv.DictReader(stream):
            if r["iterations"] == "2" and r["mode"] in ("base", "base+cal"):
                np.testing.assert_allclose(
                    float(r["ape"]),
                    float(index[r["name"], r["mode"]]["ape"]),
                    atol=1.0e-7,
                )
    for name in set(n for n, mode in index):
        assert (
            len(
                {
                    index[name, mode]["obs"]
                    for mode in (
                        "seedonly+bridge",
                        "seedonlySoft+bridge",
                        "seed+bridge",
                    )
                }
            )
            == 1
        )
        if not np.load(f"inputs/{name}.npz")["cal"][:, 1].any():
            assert (
                index[name, "direct+guided"]["ape"]
                == index[name, "direct+bridge"]["ape"]
            )
