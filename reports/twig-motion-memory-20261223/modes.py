"""Frame-local minima and IMU velocity increments. No reference data."""

import numpy as np
from pipeline import NAMES, load, pair, fb, ProcessPoolExecutor
from impulse import Forecast
from soft import Evidence
from proposals import norm


def build(n):
    a = load(n)
    k = dict(np.load("cache/" + n + ".npz"))
    z = dict(np.load("inputs/" + n + "_imu.npz"))
    f = Forecast(z, k["winner"])
    np.testing.assert_allclose(f.dt, a["dt"], atol=1.0e-6)
    N = len(f.dt)
    v = np.full((N, 3, 3), np.nan)
    E = np.full((N, 3), np.inf)
    H = np.zeros((N, 3, 3, 3))
    dv = np.full((N, 3), np.nan)
    g = None
    for i in range(N):
        prev = f.anchor(i)
        if prev is not None and prev[1] is not None:
            g = prev[1]
        if g is not None:
            dv[i] = f.F[i] - f.F[i - 1] - g * (f.mid[i] - f.mid[i - 1])
        starts = k["x"][i]
        starts = starts[np.isfinite(starts[:, 0])]
        if not len(starts):
            continue
        dt = f.dt[i]
        C = f.C[i + 1]
        obs = dict(
            short=pair(a, i), K=a["K"], R=a["R"][i], lever=a["lever"], dt=dt, fb=fb(n)
        )
        e = Evidence(obs, source="short")
        j = 0
        for loss, x in e.solve([*starts, np.zeros(3)]):
            u = -C @ x / dt
            if np.any(norm(v[i, :j] - u) < 0.1):
                continue
            v[i, j] = u
            E[i, j] = loss
            h = 1e-5
            A = np.array(
                [
                    (e.energy(x + r)[1] - e.energy(x - r)[1]) / (2 * h)
                    for r in np.eye(3) * h
                ]
            )
            H[i, j] = dt**2 * C @ ((A + A.T) * 0.5) @ C.T
            j += 1
        E[i, :j] -= E[i, 0]
    np.savez_compressed(
        "cache/" + n + "_modes", v=v, E=E, H=H, dv=dv, dt=f.dt, base=f.V
    )
    print(
        n,
        np.isfinite(E).sum(0),
        np.flatnonzero(np.isfinite(dv[:, 0]))[[0, -1]],
        np.linalg.eigvalsh(H).min(),
        flush=True,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as p:
        list(p.map(build, NAMES))
