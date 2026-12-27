"""TerraSentia support diagnostic. No step depends on the GPS-derived speed."""

import csv
from zipfile import ZipFile
import sys
from frames import ROOT
from freeze import metadata
from tools.native_joint.short_scale import corners, measure
from tools.native_joint.packet_scale import track_rows
import cv2, numpy as np

cv2.setNumThreads(1)
masked = "--masked" in sys.argv


def select(image, depth):
    if not masked:
        return corners(image, depth)
    mask = (depth > 0.0).astype("uint8")
    pts = cv2.goodFeaturesToTrack(image, 700, 0.005, 10, blockSize=5, mask=mask)
    u = pts[:, 0].astype(float) if pts is not None else np.empty((0, 2))
    u = u[(u > 14).all(1) & (u < np.array(image.shape[::-1]) - 14).all(1)]
    return image, u, depth[tuple(u.astype(int).T[::-1])]


with ZipFile(ROOT / "overnight/four_rows.zip") as z:
    ids = np.array(sorted(int(k[:-4]) for k in z.namelist() if k.endswith(".jpg")))
    a = metadata("terra", ids)
    W = a["visual"]
    gps = np.column_stack(
        [np.interp(a["time"], a["gt"][:, 0], p) for p in a["gt"][:, 1:3].T]
    )
    speeds = np.linalg.norm(np.diff(gps, axis=0), axis=1) / np.diff(a["time"])
    items = []
    for j, k in enumerate(ids):
        left, right = [
            cv2.imdecode(np.frombuffer(z.read(str(k) + ext), "B"), -1)
            for ext in (".jpg", ".png")
        ]
        if j == 0:
            y, x = np.indices(left.shape)
            ix = (
                np.minimum((y + 1) // 3, right.shape[0] - 1),
                np.minimum((x + 1) // 3, right.shape[1] - 1),
            )
        curr = select(left, right[ix] / 4000.0)
        if j:
            rows = np.vstack(
                [
                    track_rows(l[0], r[0], l[1], l[2], i, 1 - i)
                    for i, (l, r) in enumerate([(prev, curr), (curr, prev)])
                ]
            )
            d, w = measure(rows, a["K"], a["fxB"], W[j - 1].T @ W[j], True)
            items.append(
                dict(
                    start=ids[j - 1],
                    end=k,
                    anchors=len(prev[1]) + len(curr[1]),
                    matches=len(rows),
                    length=d,
                    weight=w,
                    speed=speeds[j - 1],
                    dt=a["time"][j] - a["time"][j - 1],
                    valid_fraction=np.mean(right > 0),
                )
            )
        prev = curr
with open("terra_masked.csv" if masked else "terra_support.csv", "w") as stream:
    writer = csv.DictWriter(stream, items[0])
    writer.writeheader()
    writer.writerows(items)
for mask in [speeds >= 0, speeds > 0.5, speeds <= 0.5]:
    print(
        mask.sum(),
        (np.array([r["weight"] for r in items])[mask] > 0).sum(),
        np.median(np.array([r["matches"] for r in items])[mask]),
    )
