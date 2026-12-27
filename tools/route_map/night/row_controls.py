"""Mechanism controls on the identical frame schedule. No map results in this test."""

import json
import sys
import time
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.night.pairs import Stereo, read_pair
from tools.route_map.night.scoring import Scores
from tools.route_map.night.steer import RowDirection
from tools.route_map.night.transfer import NAMES, P, body, load
from tools.route_map.night.weather import FINAL, feature


def controls(n, stride, phase, dense):
    name = f"control_{n}_{stride}_{phase}_" + ("pairs" if dense else "archive")
    if (P / (name + ".json")).exists():
        return
    tr, idx, K, T, off = load(n)
    schedule = np.loadtxt(n + "_balancedpace.txt")[:, 9]
    states = {
        k: RowDirection(FINAL)
        for k in ("brightness", "height", "flat", "axis", "blind")
    }
    out = {k: tr.copy() for k in states}
    timers = []
    model = None
    with ZipFile(P / "rosario_pairs.zip" if dense else n + "_images.zip") as f:
        if dense:
            with ZipFile(P / "rosario_dense.zip") as pre:
                meta = json.loads(pre.read("metadata.json"))
        a = time.monotonic()
        for i, x in enumerate(tr):
            due = a + (schedule[i] - schedule[0])
            time.sleep(max(0, due - time.monotonic()))
            t = time.monotonic()
            features = {}
            if i % stride == phase:
                if dense:
                    g, b = read_pair(f, i)
                    if model is None:
                        model = Stereo(K, meta, g.shape)
                    d = model.compute(g, b)
                else:
                    g, d = (
                        cv2.imdecode(np.frombuffer(f.read(str(i + off) + s), "B"), -1)
                        for s in (".jpg", ".png")
                    )
                t1 = time.monotonic()
                features["brightness"] = feature(g, d, K, i, "brightness")
                t2 = time.monotonic()
                for k in ("height", "flat"):
                    features[k] = feature(g, d, K, i, k)
                features["axis"] = features["brightness"].copy()
                features["axis"][0] = 0
                features["blind"] = np.array([0.0, 1.0, 0.5, 0.0, 1.0, 1000.0])
                timers.append([i, t1 - t, t2 - t1, time.monotonic() - t2])
            for k, state in states.items():
                out[k][i] = state.step(x, features.get(k))
    s = Scores(n)
    d = dict(
        seconds=time.monotonic() - a,
        ms=np.percentile(
            np.asarray(timers)[:, 1:] * 1000, [50, 95, 100], axis=0
        ).tolist(),
        base=s(s.tr),
        stride=stride,
        phase=phase,
        observations=len(timers),
    )
    for k, state in states.items():
        y = body(out[k], T) if state.updates else s.tr
        d[k] = dict(**s(y), updates=state.updates)
    print(name, *[round(d[k]["ape"], 4) for k in ("base", *states)], flush=True)
    (P / (name + ".json")).write_text(json.dumps(d, indent=2))
    np.savez_compressed(P / (name + ".npz"), timers=timers, **out)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for n in NAMES:
        if time.time() + 410 > int(sys.argv[1]):
            sys.exit()
        controls(n, 8, 0, False)
    for stride in [1, 2, 4, 8]:
        for phase in range(stride):
            if time.time() + 210 > int(sys.argv[1]):
                sys.exit()
            controls("rosario", stride, phase, True)
