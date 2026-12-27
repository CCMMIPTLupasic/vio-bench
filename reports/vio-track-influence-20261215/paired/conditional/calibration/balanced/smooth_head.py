"""Estimate instantaneous displacement from the causal chain of recent published positions."""

import csv
import numpy as np
from replay_cpu import load, routes, evaluate, output


def smooth(x, tau):
    out = x.copy()
    p = x[0, 1:4].copy()
    speed = None
    for i in range(1, len(x)):
        t = x[i, 0] - x[i - 1, 0]
        if speed is None or t > 1.0:
            speed = (x[i, 1:4] - p) / t
        p = p + t * speed
        e = x[i, 1:4] - p
        r = np.exp(-t / tau)
        p += (1.0 - r * r) * e
        speed += ((1.0 - r) ** 2 / t) * e
        out[i, 1:4] = p
    return out


if __name__ == "__main__":
    rows = []
    for n in routes:
        a = load(n)
        x = output(a, 15.0)[1]
        v = []
        for tau in [0.0, 0.10, 0.20, 0.30, 0.40]:
            y = smooth(x, tau) if tau else x
            ape, step = evaluate(a, y)
            v.append(f"{ape:.5f}/{step:.5f}")
            rows.append([n, tau, ape, step])
        print(n, *v, flush=True)
    with open("smoothing.csv", "w") as f:
        csv.writer(f).writerows([["ds", "tau_s", "ape", "length_2s_mae"], *rows])
