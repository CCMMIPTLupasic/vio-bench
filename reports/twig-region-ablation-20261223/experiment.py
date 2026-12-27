from pipeline import NAMES, load, pair, fb, ProcessPoolExecutor
from anchor import forecast
from impulse import Forecast
from factors import models
from soft import Evidence
import numpy as np
from pathlib import Path


def data(n):
    k = dict(np.load("cache/" + n + ".npz"))
    z = dict(np.load("inputs/" + n + "_imu.npz"))
    f = Forecast(z, k["winner"])
    dv = np.full_like(f.V, np.nan)
    g = None
    for i in range(len(f.dt)):
        past = f.anchor(i)
        if past is not None and past[1] is not None:
            g = past[1]
        if g is not None:
            dv[i] = f.F[i] - f.F[i - 1] - g * (f.mid[i] - f.mid[i - 1])
    a = dict(dt=f.dt, base=f.V, dv=dv)
    return a, forecast(a), f.C, k["x"]


def solve(o, a, n, i, C, h, proposal, side=80.0, sigma=0.25, iters=12, extra=True):
    dt = a["dt"][i]
    e = Evidence(
        dict(short=o, K=a["K"], R=a["R"][i], lever=a["lever"], dt=dt, fb=fb(n)),
        source="short",
        side=side,
    )
    h0 = -dt * C.T @ h
    starts = np.vstack((h0, proposal[np.isfinite(proposal[:, 0])], np.zeros(3)))
    rng = np.random.default_rng(42 + i)
    result = {}
    for name, model in models(e, starts, rng, extra):
        best, first = model.solve(starts, h0, dt, iters=iters, sigma=sigma)
        result[name] = -C @ best / dt
        result[name + "_startH"] = -C @ first / dt
    return result


def route(n):
    a = load(n)
    aux, h, C, props = data(n)
    est = {"h0": h}
    for i in np.flatnonzero(np.isfinite(h[:, 0])):
        o = pair(a, i)
        if not len(o):
            continue
        z = solve(o, a, n, i, C[i + 1], h[i], props[i])
        for key, v in z.items():
            if key not in est:
                est[key] = h.copy()
            est[key][i] = v
    for v in est.values():
        assert np.all(np.isfinite(v[np.isfinite(h[:, 0])]))
    np.savez_compressed("cache/" + n + "_results", **est)
    print(n, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as p:
        list(p.map(route, NAMES))
