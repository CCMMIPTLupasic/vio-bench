"""Attribute unavailable stereo increments in the original 9-second profile."""

import argparse
import csv
import tempfile
from pathlib import Path

from transfer_stereo import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "grid", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with args.output.open("w") as stream, tempfile.TemporaryDirectory() as tmp:
        writer = csv.writer(stream)
        writer.writerow(["frame", "tracked", "matched_stereo", "inliers", "outcome"])

        def observe(i, transform, elapsed, tracked, matched, gyro, initial, n):
            if transform is not None:
                status = "success"
            elif not gyro:
                status = "no_gyro"
            elif tracked < 8:
                status = "insufficient_temporal_tracks"
            elif matched < 8:
                status = "insufficient_stereo_matches"
            elif not initial:
                status = "translation_consensus_failed"
            else:
                status = "refinement_failed"
            writer.writerow([i, tracked, matched, n, status])

        measure(
            args.inputs,
            args.grid,
            9.0,
            0.0,
            240,
            Path(tmp) / "windows.csv",
            observe_step=observe,
        )


if __name__ == "__main__":
    main()
