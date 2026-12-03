"""Evaluate whether a prior cheap metric calibration transfers to raw Pi3X submaps."""

import argparse
import csv
import io
from pathlib import Path
import zipfile
import h5py
import numpy as np
from anchor_replay import readanchors, interpolate
from window_scores import load_truth


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("zip", "cheap", "images", "gt", "out"):
        ap.add_argument(k, type=Path)
    a = ap.parse_args()
    with zipfile.ZipFile(a.zip) as z:
        name = next(
            n
            for n in z.namelist()
            if "03_Tunnel-M3ED/" in n and "01_Archive/" in n and n.endswith(".csv")
        )
        model = list(csv.DictReader(io.StringIO(z.read(name).decode())))

    def stamp(r):
        return int(r["sec"]) + int(r["nsec"]) * 1e-9

    with h5py.File(a.images) as f:
        gt_t, gt = load_truth(a.gt, f["ovc/imu/calib/T_to_prophesee_left"][:])
    cheap = {round(w.start, 6): w for w in readanchors(a.cheap)}
    rows = []
    history = []
    for r, nxt in zip(model, model[1:]):
        x, y = stamp(r), stamp(nxt)
        raw = float(r["rel_trans"])
        metric = float(r["opt_rel_trans"])
        c = cheap.get(round(x, 6))
        if x >= gt_t[0] and y <= gt_t[-1]:
            ref = np.linalg.norm(np.diff(interpolate(gt_t, gt, [x, y]), axis=0)[0])
            if x >= 60 and ref > 1 and history:
                rows.append(
                    [
                        x,
                        y,
                        ref,
                        metric,
                        raw,
                        raw / np.median(history),
                        np.median(history),
                    ]
                )
        if y <= 60 and c and c.metres >= 1 and raw > 0:
            history.append(raw / c.metres)
    with a.out.open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "start_s",
                "end_s",
                "gt_m",
                "archive_m",
                "raw_units",
                "raw_early_fit_m",
                "early_units_per_m",
            ]
        )
        w.writerows(rows)
    ar = np.asarray(rows)
    for i, v in [
        (3, "archive"),
        (4, "raw numeric"),
        (5, "raw calibrated by prior stereo"),
    ]:
        print(v, len(ar), 100 * np.percentile(abs(ar[:, i] / ar[:, 2] - 1), [50, 90]))
    print(
        "early stereo windows",
        len(history),
        "model units per metre",
        np.median(history),
    )


if __name__ == "__main__":
    main()
