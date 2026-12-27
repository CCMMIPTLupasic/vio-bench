"""Dense reference check with all 1030 frames. Never use a future camera pose."""

import json
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.night.canopy import correct
from tools.route_map.night.lowcrop import estimate, sample
from tools.route_map.night.scoring import Scores
from tools.route_map.night.terra import P
from tools.route_map.night.transfer import body, load


def extract():
    cv2.setNumThreads(1)
    tr, _, K, T, off = load("rosario")
    with ZipFile(P / "rosario_dense.zip") as f:
        ids = np.arange(len(tr))
        data = {"brightness": [], "height": []}
        times = []
        for i in ids:
            im, d = (
                cv2.imdecode(np.frombuffer(f.read(str(i) + s), "B"), -1)
                for s in (".jpg", ".png")
            )
            t = perf_counter()
            p, r = sample(im, d, K)
            for mode in data:
                data[mode].append(
                    estimate(
                        p, r, np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), mode
                    )
                )
            times.append(perf_counter() - t)
    np.savez(P / "dense.npz", ids=ids, times=times, **data)
    print("ms", np.percentile(np.array(times) * 1000, [50, 95, 100]))
    a = np.load(P / "rosario_canopy.npz")
    for mode in data:
        np.testing.assert_allclose(a[mode], np.array(data[mode])[a["ids"]])


def evaluate():
    tr, _, K, T, off = load("rosario")
    z = np.load(P / "dense.npz")
    s = Scores("rosario")
    result = {"base": s(s.tr)}
    for k in ("brightness", "height"):
        for mode in ("return", "all"):
            for stride in (1, 2, 4, 8):
                trials = []
                for phase in range(stride):
                    ids = z["ids"][phase::stride]
                    y, r, updates = correct(tr, ids, z[k][ids], mode)
                    out = body(y, T) if updates else s.tr
                    trials.append(
                        dict(
                            **s(out),
                            n=len(updates),
                            yaw=float(np.degrees(r[-1])),
                            first=int(updates[0]) if updates else None,
                        )
                    )
                print(k, mode, stride, "APE", np.round([a["ape"] for a in trials], 3))
                result[f"{k}_{mode}_{stride}"] = trials
    (P / "dense.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    extract()
    evaluate()
