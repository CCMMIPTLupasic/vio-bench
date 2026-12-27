"""Diagnostic: can we recover poses of frames between reference keyframes? Not a second visit."""

import json
import zipfile

import cv2
import numpy as np
from tools.route_map.evaluate import get_align, matched, rmse, sensor
from tools.route_map.fusion import qualified
from tools.route_map.localizer import Localizer, row
from tools.route_map.verify import NAMES


def run(n, archive):
    cv2.setNumThreads(1)
    model = Localizer(n + "_portable.npz")
    tr, gt, l, R, b = get_align(n)
    records = []
    for f in archive.namelist():
        if not f.startswith(n + "/"):
            continue
        i = int(f.split("/")[-1][:-4])
        assert i not in model.ids and model.ids[0] < i < model.ids[-1]
        a = cv2.imdecode(np.frombuffer(archive.read(f), "B"), 0)
        q = model.locate(a, i + 113)
        records.append(row(i, i, tr[i, 0], q))
    rows = np.array(records)
    np.save(n + "_midway.npy", rows)
    good = np.array(list(map(qualified, rows)))
    ids, y = matched(gt, rows[:, 2])
    keep = good[ids]
    stats = dict(
        queries=len(good),
        found=int(good.sum()),
        n_gt=len(ids),
        evaluated=int(keep.sum()),
    )
    if good.any():
        body = rows[good, 3:10]
        err = np.linalg.norm(
            sensor(body, l) - sensor(tr[rows[good, 1].astype(int), 1:], l), axis=1
        )
        stats.update(agreement=np.percentile(err, [50, 95, 100]).tolist())
    if keep.any():
        ref = tr[rows[ids[keep], 1].astype(int)]
        a = sensor(rows[ids[keep], 3:10], l)
        stats.update(
            gt_rmse=rmse(np.linalg.norm(a @ R + b - y[keep], axis=1)),
            base_rmse=rmse(
                np.linalg.norm(sensor(ref[:, 1:], l) @ R + b - y[keep], axis=1)
            ),
        )
    print(n, stats, flush=True)
    return stats


if __name__ == "__main__":
    with zipfile.ZipFile("midway.zip") as archive:
        results = {n: run(n, archive) for n in NAMES}
    with open("midway.json", "w") as f:
        json.dump(results, f, indent=2)
