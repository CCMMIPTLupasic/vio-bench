from pipeline import NAMES, load, pair, fit, fb, ProcessPoolExecutor
import numpy as np


def bank(n):
    a = load(n)
    N = len(a["dt"])
    x = np.full((N, 2, 3), np.nan)
    eligible = np.zeros((N, 2), bool)
    winner = np.full((N, 3), np.nan)
    for i in range(N):
        g = fit(pair(a, i), a["K"], a["R"][i], fb(n), seed=17, keep_supported=True)
        if g is None:
            continue
        k = len(g.t)
        x[i, :k] = g.t + a["R"][i] @ a["lever"] - a["lever"]
        val = np.array([np.sum((~g.train) & (g.label == j)) for j in range(k)])
        eligible[i, :k] = (g.support >= 12) & (val >= 5) & (g.spread >= 3)
        winner[i] = x[i, g.support.argmax()]
    np.savez_compressed("cache/" + n + ".npz", x=x, eligible=eligible, winner=winner)
    print(n, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as p:
        list(p.map(bank, NAMES))
