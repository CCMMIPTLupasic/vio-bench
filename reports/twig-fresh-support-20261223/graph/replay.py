"""Paired graph replay. Run with native numerical libraries limited to a single thread."""

import os, csv, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from support import support
from spatial import ROOT, cases, setup, curve, solve, joint, align, rms, prior

HERE = Path(__file__).resolve().parent
DIR = HERE / ("controls" if "controls" in sys.argv else "runs")


def accumulate(loc, ids, age, g, frames, y, rays, f):
    """Transport the previous fresh-window correction by rotation, then add the new one."""
    out = loc.copy()
    lut = np.full((ids.max() + 1, 10), -1, int)
    lut[ids, age] = np.arange(len(ids))
    for k in range(3, 10):
        row = np.flatnonzero(age == k)
        previous = lut[ids[row], k - 1 if k % 2 else k - 2]
        row = row[previous >= 0]
        prev = previous[previous >= 0]
        if len(prev) == 0:
            continue
        rel = g[frames[row]].inv() * g[frames[prev]]
        src = rel.apply(rays(y[prev]))
        off = rel.apply(rays(y[prev] - out[prev]))
        good = (src[:, 2] > 0.1) & (off[:, 2] > 0.1)
        out[row[good]] += (
            src[good, :2] / src[good, 2:] - off[good, :2] / off[good, 2:]
        ) * f
    return out


def run(case):
    s, n = case
    os.chdir(ROOT / s)
    out = []
    short = setup(n, 2)
    full = setup(n, 9)
    a = full[0]
    aux = support(a)
    with np.load("repeat/" + n + ".npz") as data:
        np.testing.assert_array_equal(data["ix"], a["ix"])
        repeat = data["d"]
    np.testing.assert_array_equal(short[0]["ix"], a["ix"])
    np.testing.assert_array_equal(
        short[1],
        full[1]
        & (a["age"] <= 2)
        & np.isin(a["time"][a["s"]], short[-2])
        & np.isin(a["time"][a["t"]], short[-2]),
    )
    with open(n + "-ablation.csv") as stream:
        ref = next(r for r in csv.DictReader(stream) if r["mode"] == "off")
    for horizon, setting in [(2, short), (9, full)]:
        _, m, i, j, ix, g, clock, gt = setting
        if not np.array_equal(clock, short[-2]):
            assert (s, n) == ("confirm", "long")
            use = np.isin(clock, short[-2])
            index = np.cumsum(use) - 1
            keep = use[i] & use[j]
            m[m] = keep[ix]
            ix = (np.cumsum(keep) - 1)[ix[keep[ix]]]
            i, j = index[i[keep]], index[j[keep]]
            clock, gt, g = clock[use], gt[use], g[use]
        np.testing.assert_array_equal(clock, short[-2])
        np.testing.assert_array_equal(gt, short[-1])
        np.testing.assert_array_equal(clock[i[ix]], a["time"][a["s"][m]])
        np.testing.assert_array_equal(clock[j[ix]], a["time"][a["t"][m]])
        f = np.diag(a["K"])[:2]
        c = a["K"][:2, 2]

        def rays(v):
            return np.c_[(v - c) / f, np.ones(len(v))]

        x = (g[j].inv() * g[i])[ix].apply(rays(a["src"][m]))
        y = a["target"][m]
        rho = a["rho"][m]
        age = a["age"][m]
        w = curve()[age]
        ids = a["id"][m]
        init, _, _ = solve(i, j, len(clock), ix, x, rays(y), g, rho, f, w)
        z = aux[m]
        ok = np.isfinite(z[:, 0])
        late = ok & (age >= 6)
        loc = np.nan_to_num(z[:, 2:4])
        frame = np.nan_to_num(z[:, 6:8])

        # Only alter reliability within each birth/target pair. Preserve its total mass.
        def reliability(scatter):
            weight = 1 / (1 + np.nan_to_num(scatter) ** 2)
            return (
                w
                * weight
                * (np.bincount(ix, weights=w) / np.bincount(ix, weights=w * weight))[ix]
            )

        def evaluate(key, stereo, offset=0, weights=w):
            start = time.monotonic()
            estimate = np.empty(len(ids))
            q, info = joint(
                i,
                j,
                ix,
                x,
                rays(y - offset),
                g,
                rho,
                f,
                float(a["fxB"]),
                weights,
                init,
                ids,
                loops=5000,
                repeat=repeat[m] if stereo else None,
                estimated=estimate,
            )
            assert np.all(np.isfinite(q)) and info["step"] < 1e-5
            delta = align(q, gt) - gt
            near = np.where(abs(clock[:, None] - clock[None, :] - 2.04) < 0.001)
            aligned = delta + gt - gt.mean(0)
            scale = np.sum(aligned * (gt - gt.mean(0))) / np.sum(aligned**2)
            sim3 = rms(scale * aligned - (gt - gt.mean(0)))
            if key == "long_repeat" and (s, n) != ("confirm", "long"):
                np.testing.assert_allclose(rms(delta), float(ref["ape"]), atol=1.0e-6)
            out.append(
                dict(
                    series=s,
                    route=n,
                    platform=ref["platform"],
                    mode=key,
                    frames=len(gt),
                    N=len(y),
                    supported=int(ok.sum()),
                    late=int(late.sum()),
                    repeats=int((repeat[m] > 0).sum()) if stereo else 0,
                    ape=rms(delta),
                    rpe=rms(delta[near[0]] - delta[near[1]]),
                    scale=scale,
                    sim3=sim3,
                    sec=time.monotonic() - start,
                    **info,
                )
            )
            print(s, n, key, round(rms(delta), 5), info["it"], flush=True)
            np.savez(
                DIR / f"{s}-{n}-{key}.npz", q=q, clock=clock, gt=gt, estimate=estimate
            )

        if DIR.name == "controls":
            if horizon == 2:
                continue
            val, N, valid = prior(a)
            same = (val[:, None] * N)[m]
            evaluate("same_birth", True, same)
            evaluate("carry", True, accumulate(loc, ids, age, g, j[ix], y, rays, f))
            W = reliability(z[:, 0])
            evaluate("same_weight", True, same, W)
            weight = 1 / (1 + np.nan_to_num(z[:, 0]) ** 2)
            total = np.bincount(ix, weights=ok.astype(float))
            mass = np.bincount(ix, weights=ok * weight)
            W2 = w * np.where(ok, weight * (total / np.maximum(1e-12, mass))[ix], 1.0)
            np.testing.assert_allclose(
                np.bincount(ix, weights=W2), np.bincount(ix, weights=w)
            )
            evaluate("support_only", True, weights=W2)
            for seed in range(3):
                order = np.lexsort((np.random.default_rng(seed).random(len(ix)), ix))
                shuffled = np.empty(len(ix))
                shuffled[np.argsort(ix, kind="stable")] = W[order]
                np.testing.assert_allclose(
                    np.bincount(ix, weights=shuffled), np.bincount(ix, weights=w)
                )
                evaluate("shuffle" + str(seed), True, weights=shuffled)
        elif horizon == 2:
            evaluate("short", False)
            evaluate("short_repeat", True)
        else:
            evaluate("long", False)
            evaluate("long_repeat", True)
            evaluate("weighted", False, weights=reliability(z[:, 0]))
            evaluate("local", False, loc)
            evaluate("local_repeat", True, loc)
            evaluate("frame_repeat", True, frame)
            evaluate("weight_repeat", True, weights=reliability(z[:, 0]))
            evaluate("late_repeat", True, loc * late[:, None])
    with open(DIR / f"{s}-{n}.csv", "w") as stream:
        wr = csv.DictWriter(stream, fieldnames=out[0].keys())
        wr.writeheader()
        wr.writerows(out)
    return len(out)


if __name__ == "__main__":
    jobs = cases()
    if "resume" in sys.argv:
        jobs = [(s, n) for s, n in jobs if not (DIR / f"{s}-{n}.csv").exists()]
    with ProcessPoolExecutor(4) as pool:
        print(sum(pool.map(run, jobs)))
