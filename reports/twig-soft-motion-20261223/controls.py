"""Diagnostic baselines and a one-start continuation with no discrete proposals."""

from soft import Evidence
from proposals import candidates, norm
from run import save
from pathlib import Path
import numpy as np


def warm(a, initial, prior):
    x = initial
    for sigma in [16.0, 8.0, 4.0, 2.0, 1.0]:
        e = Evidence(a, sigma=sigma)
        x = e.solve([x], prior)[0][1]
    return x


def compare(path):
    a = dict(np.load(path))
    h = np.load(path.with_name(path.stem + "_prior.npy"))
    _, packet, j = path.stem.split("_")
    e = Evidence(a)
    klt = candidates(a["short"], a["K"], a["R"])[0] + e.arm
    ct = candidates(a["ct"], a["K"], a["R"])[0] + e.arm
    pool = np.vstack([klt, ct])
    out = []
    for label, prior in [("imu", h), ("none", None), ("zero", np.zeros(3))]:
        init = h if label == "imu" else np.zeros(3)
        v = np.array([e.energy(x, prior)[0] for x in pool])
        direct = e.solve([init], prior)[0][1]
        solutions = e.solve([np.zeros(3), *pool, init], prior)
        best = solutions[0][1]
        ans = dict(
            seed_only=pool[v.argmin()],
            free=best,
            single=direct,
            continuous=warm(a, init, prior),
        )
        if label == "imu":
            ans.update(h0=h, klt=klt[0], ct=ct[0])
        for method, x in ans.items():
            out.append(
                dict(
                    packet=int(packet),
                    j=int(j),
                    prior=label,
                    method=method,
                    step=norm(x),
                    extra=e.energy(x, prior)[0] - solutions[0][0],
                    distance=norm(x - best),
                )
            )
    truth = float(np.load(path.with_name(path.stem + "_truth.npy")))
    for r in out:
        r["truth"] = truth
    return out


if __name__ == "__main__":
    out = sum([compare(f) for f in sorted(Path("inputs").glob("*.npz"))], [])
    save("controls", out)
    table = []
    for name in ["shadow", "control"]:
        for prior, method in sorted(set((r["prior"], r["method"]) for r in out)):
            rows = [
                r
                for r in out
                if r["prior"] == prior
                and r["method"] == method
                and (r["packet"] in [769, 805]) == (name == "shadow")
            ]
            y = np.array([r["truth"] for r in rows])
            err = abs(np.array([r["step"] for r in rows]) - y)
            table.append(
                dict(
                    scene=name,
                    prior=prior,
                    method=method,
                    N=len(rows),
                    mae_mm=err.mean() * 1000,
                    bad=sum(err > np.maximum(0.05, 0.3 * y)),
                    same=sum(r["distance"] < 0.001 for r in rows),
                )
            )
    save("ablation", table)
