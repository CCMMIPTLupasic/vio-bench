"""Scale replay with a one-frame-delayed, centered reference for window endpoints.

Only the reference displacement used in the ratio is filtered. Archived output
steps keep their original timestamps and directions. Endpoints are interpolated
on centered positions only after their right neighbour has arrived.
"""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from anchor_replay import readanchors, replay, score_matched


def main():
    root = Path(__file__).resolve().parent
    data = root / "results"
    archive = data / "historical"
    profiles = list((archive / "cadence").glob("*.csv"))
    profiles += list((data / "physical-phases").glob("n*-w15-phase*.csv"))
    profiles += [data / "cost/graph-120-every1-r1.csv"]
    rows = []
    for d in sorted(archive.glob("*/m3ed-full/gyro_online/heading")):
        tr = np.loadtxt(d / "traj_tum.txt")
        ts, xyz = tr[:, 0], tr[:, 1:4]
        m = np.loadtxt(d / "matched_position_eval.txt")
        for path in sorted(profiles):
            if ".trace." in path.name:
                continue
            with path.open() as stream:
                costs = [float(r["cpu_wall_s"]) for r in csv.DictReader(stream)]
            a = [
                replace(w, available=w.available + c)
                for w, c in zip(readanchors(path), costs, strict=True)
            ]
            for variant in ("raw", "centered"):
                out, _, log = replay(ts, xyz, a, center_reference=variant == "centered")
                base, ape = score_matched(m, ts, xyz, out)
                rows.append(
                    [d.parents[2].name, path.stem, variant, len(log), base, ape]
                )
    with (archive / "endpoint-scores.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["run", "schedule", "reference", "updates", "baseline_m", "APE_m"]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
