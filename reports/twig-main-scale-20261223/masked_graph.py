"""Exploratory TerraSentia support change. Visual prior used in both variants."""

import numpy as np
from graph_test import solve, evaluate
from observer import save


def main():
    report = []
    for n in ("terra-900", "terra-2340"):
        a = dict(np.load("inputs/" + n + ".npz"))
        gt = a.pop("gt")
        for tag in ("support", "masked"):
            x = np.genfromtxt("terra_" + tag + ".csv", names=True, delimiter=",")
            idx = int(n.split("-")[1]) // 4
            z = x[idx : idx + 31]
            pairs = np.c_[z["length"], z["weight"]]
            if tag == "support":
                np.testing.assert_allclose(a["cal"], pairs, atol=1.0e-7)
            a["cal"] = pairs
            for limit in (2, 8):
                p, R, failed, obs = solve(n, a, "base+cal", limit, last=22)
                score = evaluate(gt, a["time"], p, R, a)
                row = dict(
                    n=n,
                    selector=tag,
                    iterations=limit,
                    support=int((pairs[:, 1] > 0).sum()),
                    failed=failed,
                    **score,
                )
                report.append(row)
                print(n, tag, limit, row["support"], round(row["ape"], 4))
    save("terra_control", report)


if __name__ == "__main__":
    main()
