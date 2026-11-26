"""Time two archive BA operations on a saved track_depth_latest.npz (CPU)."""

import argparse
import json
from pathlib import Path
import statistics
import tempfile
import time

import numpy as np


def last_pair_mask(keys, axis=None):
    _, reverse_indices = np.unique(keys[::-1], axis=axis, return_index=True)
    keep = np.zeros(len(keys), dtype=bool)
    keep[len(keys) - 1 - reverse_indices] = True
    return keep


def measure(operation, repetitions):
    operation()
    samples = []
    for _ in range(repetitions):
        start = time.perf_counter()
        operation()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


def run(snapshot, repetitions):
    with np.load(snapshot, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    points = arrays["point_id"]
    frames = arrays["target_frame"]
    for field in (points, frames):
        if (
            field.dtype.kind not in "iu"
            or np.any(field < 0)
            or np.any(field > 2**32 - 1)
        ):
            raise ValueError(
                "Packing requires unsigned 32-bit values in both ID fields"
            )

    def pair_mask():
        return last_pair_mask(np.stack([points, frames], axis=1), axis=0)

    def packed_mask():
        keys = (points.astype(np.uint64) << np.uint64(32)) | frames.astype(np.uint64)
        return last_pair_mask(keys)

    for mask in (pair_mask(), packed_mask()):
        np.testing.assert_array_equal(mask, arrays["unique"])
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "snapshot.npz"
        save_ms = measure(lambda: np.savez_compressed(target, **arrays), repetitions)
        return {
            "rows": len(points),
            "unique_pairs": int(np.count_nonzero(arrays["unique"])),
            "compressed_bytes": target.stat().st_size,
            "repetitions": repetitions,
            "save_npz_median_ms": save_ms,
            "unique_pair_rows_median_ms": measure(pair_mask, repetitions),
            "unique_packed_median_ms": measure(packed_mask, repetitions),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--repetitions", type=int, default=20)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    print(json.dumps(run(args.snapshot, args.repetitions), indent=2))
