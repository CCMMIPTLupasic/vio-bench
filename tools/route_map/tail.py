"""Run camera-only localization on all 480 images withheld from Balanced."""

import zipfile
from time import perf_counter

import cv2
import numpy as np
from tools.route_map.fusion import qualified
from tools.route_map.localizer import Localizer, row


def run():
    cv2.setNumThreads(1)
    model = Localizer("park_portable.npz")
    old = zipfile.ZipFile("park_images.zip")
    extra = zipfile.ZipFile("tail_images.zip")
    records = []
    times = []
    proof = {}
    for i, ns in np.loadtxt("park_tail.txt", dtype="int64"):
        file = str(i) + ".jpg"
        img = cv2.imdecode(
            np.frombuffer((old if file in old.namelist() else extra).read(file), "B"), 0
        )
        t = perf_counter()
        ans = model.locate(img, i)
        times.append(perf_counter() - t)
        records.append(row(i, i, ns * 1.0e-9, ans))
        if ans:
            proof[str(i)] = np.c_[ans["pairs"], ans["query_uv"]]
    records = np.asarray(records)
    print(len(records), sum(map(qualified, records)), np.percentile(times, [50, 95]))
    np.savez("tail.npz", out=records, times=times, **proof)


if __name__ == "__main__":
    run()
