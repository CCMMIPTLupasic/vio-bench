"""Recompute field spectra after image arrival at the recorded wheel clock.
The files are sparse observations, not the original full-rate camera.
Reference GNSS is read only after acquiring and processing the stream.
"""

import json
import sys
import time

import cv2
import numpy as np
from tools.route_map.night.heldout import HELD
from tools.route_map.night.recovery import Reacquire
from tools.route_map.night.v2study import (
    C,
    P,
    Rotation,
    cloud,
    compare,
    estimate,
    tracks,
)
from tools.route_map.night.validation import SEQS


def run(folder, pace):
    z = np.load(folder / "v2nav.npz")
    tr = z["wheel"]
    r = (
        Rotation.from_matrix(C)
        * Rotation.from_quat(tr[:, 4:8])
        * Rotation.from_matrix(C).inv()
    )
    wheel = np.c_[tr[:, 0], np.einsum("ij,nj->ni", C, tr[:, 1:4]), r.as_quat()]
    d = np.load(folder / "v2obs.npz")
    ids = np.searchsorted(wheel[:, 0], d["stamps"])
    queue = {int(i): int(j) for j, i in enumerate(ids) if 0 < i < len(tr)}
    assert len(queue) == sum((ids > 0) & (ids < len(tr)))
    states = {k: Reacquire() for k in ("brightness", "height", "flat", "blind")}
    out = {k: wheel.copy() for k in states}
    timers = []
    sampling = []
    start = time.monotonic()
    for i, x in enumerate(wheel):
        due = start + (x[0] - wheel[0, 0])
        if pace:
            time.sleep(max(0, due - time.monotonic()))
        tick = time.monotonic()
        obs = {}
        if i in queue:
            j = queue[i]
            with np.load(folder / "v2" / f"{d['indices'][j]}.npz") as a:
                stamp = a["stamp"].item() * 1.0e-9
                assert wheel[i - 1, 0] < stamp <= x[0]
                cache = {"ir": a["ir"], "mm": a["mm"]}
            t0 = time.monotonic()
            p, g = cloud(cache)
            t1 = time.monotonic()
            for k in ["brightness", "height", "flat"]:
                if k == "flat":
                    p, g = cloud(cache, True)
                obs[k] = estimate(
                    p,
                    g,
                    np.array([0.0, 0.0, 1.0]),
                    np.array([0.0, 1.0, 0.0]),
                    "height" if k == "height" else "brightness",
                )
                if k == "brightness":
                    t2 = time.monotonic()
                if k == "height":
                    t3 = time.monotonic()
                np.testing.assert_allclose(
                    obs[k], d[k][j], rtol=0.0, atol=1.0e-6, equal_nan=True
                )
            obs["blind"] = np.array([0.0, 1.0, 0.5, 0.0, 1.0, 1000.0])
            sampling.append(
                [
                    i,
                    t0 - tick,
                    t1 - t0,
                    t2 - t1,
                    t3 - t2,
                    time.monotonic() - t3,
                    x[0] - stamp,
                ]
            )
        for k, state in states.items():
            out[k][i] = state.step(x, obs.get(k))
        timers.append([tick - due, time.monotonic() - tick, time.monotonic() - due])
    elapsed = time.monotonic() - start
    # Compare using the same rigid transform protocol as the pre-registered test.
    _, gt = tracks(folder)
    prev = json.loads((folder / "comparison.json").read_text())

    def ms(x):
        return np.percentile(np.asarray(x) * 1000, [50, 95, 100], axis=0).tolist()

    results = dict(
        seconds=elapsed,
        poses=len(wheel),
        pairs=len(queue),
        wall=pace,
        stats=ms(timers),
        samples=ms(np.asarray(sampling)[:, 1:]),
    )
    for k, x in out.items():
        score = compare(x, gt)[0]
        np.testing.assert_allclose(
            score["xy"],
            prev["recover" if k == "brightness" else "recover_" + k]["xy"],
            atol=1.0e-7,
            rtol=0.0,
        )
        results[k] = dict(**score, events=states[k].recoveries)
    print(
        folder,
        len(queue),
        round(elapsed, 2),
        *[round(results[k]["xy"], 3) for k in states],
        flush=True,
    )
    if pace:
        np.savez_compressed(
            folder / "clock_field.npz", **out, timers=timers, sampling=sampling
        )
        (folder / "clock_field.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if sys.argv[1] == "dry":
        run(P / SEQS[1], False)
    else:
        for folder in [*(P / n for n in HELD), *(P / n for n in SEQS), P]:
            if (folder / "clock_field.json").exists():
                continue
            if time.time() + np.ptp(
                np.load(folder / "v2nav.npz")["wheel"][:, 0]
            ) + 10 > int(sys.argv[1]):
                break
            run(folder, True)
