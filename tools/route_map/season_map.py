"""Cross-season pose candidates on the entire available FoMo summer reference."""

from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.build import make_map
from tools.route_map.fusion import qualified
from tools.route_map.localizer import Localizer, row
from tools.route_map.run import inputs


def build():
    K, T, tr, ts, idx, xy, orb = inputs("summer")
    z = np.load("summer_sift.npz")
    uv = np.split(z["rows"], z["cuts"][1:-1])
    d = np.split(z["des"], z["cuts"][1:-1])
    print(
        make_map(
            "summer_full.npz", K, T, tr[idx], idx, list(zip(orb, uv, d)), workers=3
        ),
        flush=True,
    )


def query():
    model = Localizer("summer_full.npz")
    z = np.load("winter.npz")
    rows = []
    records = {}
    with ZipFile("winter_images.zip") as archive:
        for j, (i, t) in enumerate(zip(z["ids"], z["ns"])):
            gray = cv2.imdecode(np.frombuffer(archive.read(str(i) + ".jpg"), "B"), 0)
            q = model.locate(gray, 1000 + j)
            rows.append(row(j, i, t * 1e-9, q))
            if q:
                records[str(i)] = np.c_[q["pairs"], q["query_uv"]]
    np.savez("seasons_full.npz", out=rows, **records)
    print(sum(map(qualified, rows)))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    build()
    query()
