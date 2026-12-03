"""Measure cheaper physical schedules on the archived pure-LK sequence."""

import csv
import json
import re
from pathlib import Path

import numpy as np

from anchor_replay import Anchor, readanchors, replay, score_matched


def main():
    root = Path(__file__).resolve().parent / "results"
    archive = root / "historical"
    inputs = archive / "lk-tracker/m3ed-full/gyro_online/heading"
    poses = np.loadtxt(inputs / "traj_tum.txt")
    matched = np.loadtxt(inputs / "matched_position_eval.txt")
    previous = json.loads((inputs / "metrics.json").read_text())
    ts, xyz = poses[:, 0], poses[:, 1:4]
    rows = []
    profiles = [
        (root / "cost/graph-120-every1-r1.csv", 1.8, 0),
        (archive / "cadence/n120-period1p8-phase7.csv", 1.8, 7),
    ]
    profiles.extend(
        (archive / f"cadence/n120-period3p6-phase{k}.csv", 3.6, k)
        for k in (0, 7, 15, 22)
    )
    for window, phases in [(15, (0, 7, 15, 22, 30)), (30, (0, 7, 15, 22, 30, 45))]:
        for phase in phases:
            profiles.append(
                (
                    archive / f"cadence/w{window}-every3-phase{phase}.csv",
                    round(3 * window * 0.12, 1),
                    phase,
                )
            )
    for file, period, phase in profiles:
        with file.open() as stream:
            costs = [float(r["cpu_wall_s"]) for r in csv.DictReader(stream)]
        anchors = [
            Anchor(a.start, a.end, a.metres, a.available + cost)
            for a, cost in zip(readanchors(file), costs, strict=True)
        ]
        out, _, history = replay(ts, xyz, anchors)
        base, corrected = score_matched(matched, ts, xyz, out)
        assert abs(base - previous["ape_se3_rmse_m"]) < 1e-6
        wall = float(
            re.search(r"wall ([\d.]+)s", file.with_suffix(".log").read_text())[1]
        )
        rows.append(
            [
                file.name,
                period,
                round(phase * 0.12, 2),
                wall,
                len(history),
                base,
                corrected,
            ]
        )
    with (archive / "cadence-scores.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "profile",
                "period_s",
                "phase_s",
                "donor_wall_s",
                "updates",
                "baseline_m",
                "APE_m",
            ]
        )
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
