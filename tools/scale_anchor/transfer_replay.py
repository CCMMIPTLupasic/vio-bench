"""Apply the M3ED scale filter unchanged to time-overlapping LK and FoundationVIO runs."""

import argparse
import csv
import io
import itertools
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from anchor_replay import Anchor, interpolate, replay, rigid_rmse


def stamp(row):
    return int(row["sec"]) + 1e-9 * int(row["nsec"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("foundation_zip", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "results/other-lk"
    rows = []
    # prism.position_in_imu from the prepared dataset's lever.yaml, in metres.
    rigs = {
        "park": (
            "ROVER-Park",
            [0.07057006986554, 0.1742628514738404, -0.40500919218331277],
        ),
        "rosario": (
            "Rosario-Soy-Rows",
            [0.5219154005394766, 0.01451421133306469, -0.2859836755324583],
        ),
        "garden": (
            "ROVER-Garden",
            [0.07057006986554, 0.1742628514738404, -0.40500919218331277],
        ),
    }
    with zipfile.ZipFile(args.foundation_zip) as bundle:
        for name, (identifier, lever) in rigs.items():
            folder = root / name
            tr = np.loadtxt(folder / "traj_tum.txt")
            matched = np.loadtxt(
                folder
                / (
                    "common_gt_aligned.txt"
                    if name == "park"
                    else "matched_position_eval.txt"
                )
            )
            ts, xyz, times = tr[:, 0], tr[:, 1:4], matched[:, 0]
            arms = Slerp(ts, Rotation.from_quat(tr[:, 4:8]))(times).apply(lever)

            original_marker = interpolate(ts, xyz, times) + arms
            archived = rigid_rmse(matched[:, 1:4], matched[:, 4:7])
            assert rigid_rmse(original_marker, matched[:, 1:4]) < 0.0001
            assert (
                abs(rigid_rmse(original_marker, matched[:, 4:7]) - archived) < 0.00001
            )
            for file in bundle.namelist():
                if identifier not in file:
                    continue
                batch = list(csv.DictReader(io.StringIO(bundle.read(file).decode())))
                anchors = [
                    Anchor(stamp(a), stamp(b), float(a["opt_rel_trans"]), stamp(b))
                    for a, b in itertools.pairwise(batch)
                ]
                overlap = [a for a in anchors if a.start >= ts[0] and a.end <= ts[-1]]
                if not overlap:
                    print(name, "no overlapping batches", file)
                    continue
                for phase in range(5):
                    for centered in (False, True):
                        out, _, history = replay(
                            ts,
                            xyz,
                            anchors[phase::5],
                            lag=1.8,
                            center_reference=centered,
                        )
                        score = rigid_rmse(
                            interpolate(ts, out, times) + arms, matched[:, 4:7]
                        )
                        rows.append(
                            [
                                name,
                                file.split("/")[1],
                                len(matched),
                                len(overlap),
                                phase,
                                "centered" if centered else "raw",
                                len(history),
                                archived,
                                score,
                                float(
                                    np.median(
                                        np.diff([a.start for a in anchors[phase::5]])
                                    )
                                ),
                            ]
                        )
    with (root / "transfer.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sequence",
                "export",
                "gt_count",
                "overlapping_windows",
                "phase_index",
                "reference",
                "updates",
                "baseline_m",
                "APE_m",
                "median_period_s",
            ]
        )
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
