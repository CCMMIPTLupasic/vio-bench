"""TerraSentia four_rows as an external appearance control. No assumption of IMU or calibrated GPS lever."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.build import encode, make_map
from tools.route_map.fusion import qualified
from tools.route_map.localizer import Localizer, row
from tools.route_map.mapper import word_ids

K = np.array(
    [
        [342.5251159667969, 0, 407.8915100097656],
        [0, 342.5251159667969, 221.78985595703125],
        [0, 0, 1.0],
    ]
)
P = Path("overnight")


def xy_at(g, t):
    lat, lon = g[0, 1:3]
    v = (
        np.column_stack(((g[:, 2] - lon) * np.cos(np.deg2rad(lat)), g[:, 1] - lat))
        * np.pi
        / 180
        * 6371000
    )
    return np.stack([np.interp(t, g[:, 0] * 1.0e-9, q) for q in v.T], axis=1)


def run():
    cv2.setNumThreads(1)
    with ZipFile(P / "four_rows.zip") as f:
        tr = np.loadtxt(f.open("camera.txt"))
        ts = np.loadtxt(f.open("timestamps.csv"), delimiter=",", usecols=0) * 1.0e-9
        np.testing.assert_allclose(tr[:, 0], ts, rtol=0, atol=2.0e-6)
        refs = np.arange(0, int(len(tr) * 0.4), 8)
        m = int(refs[-1])

        def read(i, s=".jpg"):
            return cv2.imdecode(np.frombuffer(f.read(str(i) + s), "B"), -1)

        def record(i):
            return encode(read(i), read(i, ".png").astype("f") / 4000, step=3)

        with ThreadPoolExecutor(3) as pool:
            features = list(pool.map(record, refs))
        target = P / "terra_map.npz"
        info = make_map(target, K, np.eye(4), tr[refs], refs, features, workers=3)
        model = Localizer(target)
        print(info, flush=True)
        for group, ids in [
            ("inside", np.arange(4, m, 8)),
            ("later", np.arange(m + 152, len(tr), 4)),
        ]:
            rows = []
            best = []
            for j, i in enumerate(ids):
                gray = read(i)
                q = model.locate(gray, i + 4000)
                rows.append(row(j, i, ts[i], q))
                _, d = model.orb.detectAndCompute(gray, None)
                if d is None:
                    best.append(-1)
                    continue
                keys = np.unique(word_ids(d))
                scores = np.asarray(model.index[keys].T @ model.idf[keys]).ravel()
                best.append(int(refs[np.argmax(scores)]))
            gt = xy_at(np.loadtxt(f.open("gps.csv"), delimiter=","), ts)
            dist = np.linalg.norm(gt[ids, None] - gt[None, refs], axis=-1).min(1)
            picked = np.linalg.norm(gt[ids] - gt[best], axis=1)
            out = np.asarray(rows)
            mask = np.array(list(map(qualified, rows)))
            info[group] = dict(
                queries=len(ids),
                accepted=int(mask.sum()),
                raw=int(np.isfinite(out[:, 3]).sum()),
                nearest=np.percentile(dist, [0, 50, 100]).tolist(),
                within1=int(sum(dist < 1.0)),
                far=int(sum(dist >= 2)),
                far_accepted=int(sum((dist >= 2) & mask)),
                retrieved1=int(sum(picked < 1.0)),
            )
            np.savez(
                P / ("terra_" + group + ".npz"),
                out=out,
                dist=dist,
                top=best,
                xy=gt,
                picked=picked,
                valid=mask,
            )
            print(group, info[group], flush=True)
            (P / "terra.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    run()
