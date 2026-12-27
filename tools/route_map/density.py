"""Rebuild M3ED without the test frames. No odometry after the end of the map."""

import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tools.route_map.build import encode, make_map
from tools.route_map.midway import run


def study():
    tr = np.loadtxt("m3ed_balancedpace.txt")[:, :8]
    c = np.load("m3ed_cam.npz")
    archive = zipfile.ZipFile("m3ed_dense.zip")
    holdout = zipfile.ZipFile("midway.zip")
    ids = np.array(
        sorted(int(f[:-4]) - 34 for f in archive.namelist() if f.endswith(".jpg"))
    )
    assert np.array_equal(ids, [i for i in range(393) if i % 8 != 4])

    def reader(i):
        def read(s):
            return cv2.imdecode(np.frombuffer(archive.read(str(i + 34) + s), "B"), -1)

        return encode(read(".jpg"), read(".png").astype("f") / 4000, 3)

    with ThreadPoolExecutor(3) as pool:
        obs = list(pool.map(reader, ids))
    result = {}
    for stride in [8, 2, 1]:
        mask = ids % stride == 0
        data = [v for i, v in enumerate(obs) if mask[i]]
        d = Path("density" + str(stride))
        d.mkdir(exist_ok=True)
        for f in ("m3ed_balancedpace.txt", "m3ed_cam.npz"):
            if not (d / f).exists():
                (d / f).write_bytes(Path(f).read_bytes())
        q = make_map(
            d / "m3ed_portable.npz",
            c["K"],
            c["T"],
            tr[ids[mask]],
            ids[mask],
            data,
            workers=3,
        )
        os.chdir(d)
        try:
            q.update(run("m3ed", holdout))
        finally:
            os.chdir("..")
        q["frames"] = int(mask.sum())
        result[stride] = q
        Path("density.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    study()
