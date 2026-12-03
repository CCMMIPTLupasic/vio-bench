"""Evaluate how often a saturated calibration estimate flags moving windows with bad scale."""

import argparse
import csv
from pathlib import Path
import numpy as np


def evaluate(root, configs):
    out = []
    for key in configs:
        path = root / key / "calibration-comparison.csv"
        if not path.exists():
            path = root / key / "comparison.csv"
        data = list(csv.DictReader(path.open()))
        for name, prior in [("shrink", 1.5), ("zero_shrink", 0.0)]:
            f = root / key / (name + ".csv.trace.csv")
            if not f.exists():
                continue
            trace = np.genfromtxt(f, delimiter=",", names=True)
            for r in data:
                if r["method"] != name or not r["ratio"]:
                    continue
                a, b = float(r["start_s"]), float(r["end_s"])
                parts = trace[(trace["t_s"] >= a - 1e-8) & (trace["t_s"] < b - 1e-8)]
                saturated = np.mean(np.abs(parts["bias_px"] - prior) >= 0.4999)
                out.append(
                    [key, name, a, b, float(r["ratio"]), saturated, saturated >= 0.5]
                )
    with (root / "offset-saturation.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "sequence",
                "method",
                "start_s",
                "end_s",
                "ratio",
                "saturated_fraction",
                "flagged",
            ]
        )
        w.writerows(out)
    for key in configs:
        for name in ["shrink", "zero_shrink"]:
            v = [r for r in out if r[0] == key and r[1] == name]
            if v:
                print(
                    key,
                    name,
                    [
                        (
                            len(g),
                            round(100 * np.median([abs(r[4] - 1) for r in g]), 2)
                            if g
                            else None,
                        )
                        for g in ([r for r in v if not r[-1]], [r for r in v if r[-1]])
                    ],
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("seqs", nargs="+")
    a = p.parse_args()
    evaluate(a.results, a.seqs)
