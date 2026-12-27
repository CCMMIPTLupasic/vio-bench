import json

import numpy as np
from tools.route_map.night.scoring import Scores
from tools.route_map.night.steer import Policy, apply, batch
from tools.route_map.night.transfer import NAMES, P, body, load


def assemble(z, k):
    b = z["brightness"]
    h = z["height"]
    if k == "both":
        a = b.copy()
        a[:, 0] = (b[:, 0] + h[:, 0]) / 2
        a[(abs(b[:, 0] - h[:, 0]) > np.deg2rad(3)) | (h[:, 1] < 0.15), 1] = 0
        return a
    return z[k]


def run(n, policy=Policy(), k="brightness", stride=1, phase=0, dense=True, check=False):
    tr, idx, K, T, off = load(n)
    s = Scores(n)
    z = np.load(P / ("dense.npz" if n == "rosario" and dense else n + "_canopy.npz"))
    ids = z["ids"][phase::stride]
    f = assemble(z, k)[phase::stride]
    y, d = batch(tr, ids, f, policy)
    if check:
        a, b = apply(tr, ids, f, policy)
        np.testing.assert_allclose(d, b, atol=1.0e-9)
        np.testing.assert_allclose(a, y, atol=1.0e-9)
    out = body(y, T) if d[-1, 2] > 0 else s.tr.copy()
    res = dict(
        **s(out),
        n=int(d[-1, 2]),
        active=bool(d[-1, 3]),
        angle=float(np.rad2deg(d[-1, 0])),
    )
    return res, d, out


def study():
    result = {}
    for n in NAMES:
        res, d, out = run(n, check=True)
        result[n] = res
        np.savez(P / f"steer_{n}.npz", out=out, diag=d)
        print(n, res["ape"], res["n"], res["angle"])
    for k in ("brightness", "height", "both"):
        for step in (1, 2, 4, 8):
            cases = [run("rosario", k=k, stride=step, phase=p)[0] for p in range(step)]
            result[f"{k}_{step}"] = cases
            print(k, step, np.round([q["ape"] for q in cases], 3))
    (P / "steer.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    study()
