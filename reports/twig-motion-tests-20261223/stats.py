from pipeline import NAMES, save
from collections import Counter
import csv, numpy as np


def read(n):
    with open(n + ".csv") as f:
        return list(csv.DictReader(f))


def num(rows, k):
    return np.array([float(r[k]) for r in rows])


def describe(n, x, methods):
    g = num(x, "truth")
    valid = np.isfinite(g)
    q = valid & np.isfinite(num(x, "estimate"))
    print(
        n,
        len(x),
        sum(valid),
        sum(q),
        sum(num(x, "groups") == 2),
        Counter(r["status"] for r in x),
    )

    def m(err, sel):
        return [
            round(a, 4)
            for a in [
                np.mean(err[sel]),
                np.median(err[sel]),
                np.percentile(err[sel], 90),
            ]
        ]

    for k in methods:
        err = abs(num(x, k) - g)
        print(
            k,
            m(err, q),
            m(err, valid) if k != "estimate" else "",
            m(err, valid & ~q) if any(valid & ~q) and k != "estimate" else "",
        )
    if "original" in methods:
        e = abs(num(x, "original") - g)
        d = abs(num(x, "estimate") - g)
        bad = (e > np.maximum(0.05, g * 0.3)) & valid
        print(
            "bad, rejected, remaining, new",
            sum(bad),
            sum(bad & ~q),
            sum(q & (d > np.maximum(0.05, g * 0.3))),
            sum(q & ~bad & (d > np.maximum(0.05, g * 0.3))),
        )


def full():
    rows = read("full")
    for n in NAMES:
        x = [r for r in rows if r["route"] == n]
        describe(n, x, ["original", "majority", "closest", "estimate"])


if __name__ == "__main__":
    full()
