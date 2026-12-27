"""Recompute the Rosario map hypotheses in PoseStream on consecutive real frames."""

import json, zipfile
from pathlib import Path
import cv2, numpy as np
from dataclasses import replace
from bench import get, streaming, publish, FB
from rosario import Stereo


def check():
    x, obs, tuning, updates = get("rosario")
    s = streaming.PoseStream(
        x["T"],
        x["K"],
        x["stamps"],
        x["rates"],
        x["acc"],
        tuning=replace(tuning, observer_steps="vector"),
    )
    s.course._observe = lambda native, image: updates.get(native[0])
    s.enable_motion("depth", FB["rosario"])
    root = Path("../vio-3d-20261214/overnight/bundle-check/overnight")
    with zipfile.ZipFile(root / "rosario_dense.zip") as z:
        stereo = Stereo(x["K"], json.loads(z.read("metadata.json")), (376, 672))
    y = []
    with zipfile.ZipFile(root / "rosario_pairs.zip") as z:
        ns = np.loadtxt(z.open("ns.txt")) * 1.0e-9
        np.testing.assert_allclose(ns, x["head"][:, 0], rtol=0.0, atol=5.0e-7)
        for i, v in enumerate(x["native"]):
            if v[0] > x["at"][-1]:
                break
            left, right = [
                cv2.imdecode(np.frombuffer(z.read(f"{side}{i}.png"), "B"), 0)
                for side in "lr"
            ]
            rho = stereo.compute(left, right)
            y.extend(s.push(v, x["projected"][i], left, lambda: obs[i - 2], rho=rho))
            if i % 100 == 0:
                print(i, flush=True)
    p = publish(x, np.asarray(y))
    np.save("paths/rosario_frames.npy", p)
    diff = np.max(abs(p - np.load("paths/rosario_depth+vector.npy")))
    print("full depth max absolute pose diff", diff, flush=True)
    assert diff < 1.0e-6


if __name__ == "__main__":
    check()
