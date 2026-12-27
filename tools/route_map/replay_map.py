"""Simulate delayed map feedback from actual query images and frozen TWIG output."""

import sys
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.fusion import fuse
from tools.route_map.localizer import Localizer, export, row
from tools.route_map.run import inputs


def replay(name):
    cv2.setNumThreads(1)
    export(name)
    model = Localizer(name + "_portable.npz")
    _, _, tr, ts, idx, _, _ = inputs(name)
    start = len(model.C)
    timing = []
    rows = []
    details = {}
    with ZipFile(name + "_images.zip") as archive:
        for j in range(start, len(ts)):
            i = idx[j]
            if i >= len(tr) or ts[j] - ts[start - 1] < 15:
                continue
            img = cv2.imdecode(
                np.frombuffer(
                    archive.read(str(i + (34 if name == "m3ed" else 0)) + ".jpg"),
                    np.uint8,
                ),
                0,
            )
            t = perf_counter()
            result = model.locate(img, j + 1000)
            timing.append(perf_counter() - t)
            rows.append(row(j, i, ts[j], result))
            if result:
                details[str(j)] = np.c_[result["pairs"], result["query_uv"]]
    out = np.asarray(rows)
    poses, steps = fuse(tr, out)
    print(name, len(rows), len(steps), np.percentile(timing, [50, 95, 100]), flush=True)
    np.savez(name + "_replay.npz", out=out, times=timing, steps=steps, **details)
    np.savetxt(name + "_feedback.txt", poses, fmt="%.17g")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        replay(name)
