"""Diagnostic controls only. Never change the parameter files of the estimator."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from tools.native_joint import joint_packet
from bench import get, run, score, independent, save, scale

solve = joint_packet._solve


def discard(*args, **kw):
    d = solve(*args, **kw)
    d[10:] = 0.0
    return d


def task(n):
    x, obs, tuning, updates = get(n)
    out = []
    base = next(
        r
        for r in csv.DictReader(Path("metrics.csv").read_text().splitlines())
        if r["route"] == n and r["mode"] == "layers"
    )
    try:
        for mode in ["discard", "endpoint", "base+endpoint"] + (
            ["depth+endpoint"] if n == "rosario" else []
        ):
            joint_packet._solve = discard if mode == "discard" else solve
            key = {"discard": "layers+vector", "endpoint": "layers+endpoint"}.get(
                mode, mode
            )
            p, counts = run(x, obs, tuning, updates, n, key)
            assert counts["sha"] == base["sha"]
            r = score(x, p)
            k, e = independent(x, p)
            assert k == r["paired"] and abs(e - r["ape"]) < 1.0e-6
            out.append(dict(route=n, mode=mode, **r, **scale(x, p), **counts))
            print(n, mode, round(e, 6), round(out[-1]["scale10"], 4), flush=True)
            np.save("paths/" + n + "_" + mode, p)
    finally:
        joint_packet._solve = solve
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        save(
            "diagnostics",
            sum(
                pool.map(
                    task, ["park", "garden", "rosario", "m3ed", "winter", "summer"]
                ),
                [],
            ),
        )
