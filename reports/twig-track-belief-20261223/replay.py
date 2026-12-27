import numpy as np
from impulse import Forecast
from memory import simulate
from pipeline import NAMES, save


def route(n):
    k = dict(np.load("bank/" + n + ".npz"))
    z = dict(np.load("inputs/" + n + "_imu.npz"))
    f = Forecast(z, k["winner"])
    start = next(
        i
        for i in range(len(f.dt))
        if (a := f.anchor(i)) is not None and a[1] is not None and a[0][-1] == i - 1
    )
    rows = simulate(f, k, start, len(f.dt), "imu_safe")
    pick = np.full(len(f.dt), -1)
    for r in rows:
        pick[r["i"]] = r["pick"]
    np.save("bank/" + n + "_pick.npy", pick)


if __name__ == "__main__":
    for n in NAMES:
        route(n)
