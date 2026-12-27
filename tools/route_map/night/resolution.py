"""Diagnostic suppression of sub-bin angle updates for the low-crop spectrum."""

import json
import sys
import time
from dataclasses import replace
from math import atan, degrees
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.night.pairs import Stereo, read_pair
from tools.route_map.night.protocol import perturb
from tools.route_map.night.scoring import Scores
from tools.route_map.night.steer import RowDirection
from tools.route_map.night.transfer import P, body, load
from tools.route_map.night.weather import FINAL, feature


class Resolution(RowDirection):
    def __init__(self, multiple=1.0):
        super().__init__(FINAL)
        self.multiple = multiple

    def observe(self, x, f):
        calibrated = self.spacing is not None
        super().observe(x, f)
        if not calibrated and self.spacing is not None:
            self.p = replace(
                self.p,
                deadband=self.multiple * degrees(atan(self.spacing / (512 * 0.04))),
            )


def run(kind, pace):
    tag = P / f"resolution_{kind}"
    if tag.with_suffix(".json").exists() and pace:
        return
    tr, idx, K, T, off = load("rosario")
    clock = np.loadtxt("rosario_balancedpace.txt")[:, 9]
    policies = {
        "standard": RowDirection(FINAL),
        "half": Resolution(0.5),
        "bin": Resolution(),
        "double": Resolution(2.0),
    }
    out = {k: tr.copy() for k in policies}
    timings = []
    with (
        ZipFile(P / "rosario_pairs.zip") as f,
        ZipFile(P / "rosario_dense.zip") as meta,
    ):
        start = time.monotonic()
        stereo = None
        for i, x in enumerate(tr):
            due = start + (clock[i] - clock[0])
            if pace:
                time.sleep(max(0, due - time.monotonic()))
            t = time.monotonic()
            g, b = read_pair(f, i)
            if stereo is None:
                stereo = Stereo(K, json.loads(meta.read("metadata.json")), g.shape)
            if kind in ("blur", "occluded", "exposure"):
                g = perturb(g, kind, i)
                b = perturb(b, kind, i + 4000)
            if kind == "mismatch":
                b = np.clip(b * 0.7 + 12, 0, 255).astype("B")
            d = stereo.compute(g, b)
            obs = feature(
                g,
                d,
                K,
                i,
                kind
                if kind
                in (
                    "near",
                    "far",
                    "sparse10",
                    "gap_turn",
                    "sparse30",
                    "depth_noise",
                    "error_left",
                    "error_right",
                )
                else "brightness",
            )
            if kind == "gap_turn" and 155 < x[0] - tr[0, 0] < 182:
                obs = None
            for key, model in policies.items():
                out[key][i] = model.step(x, obs)
            timings.append(time.monotonic() - t)
    scores = Scores("rosario")
    results = {"seconds": time.monotonic() - start, "base": scores(scores.tr)}
    estimates = {}
    for k, obj in policies.items():
        y = body(out[k], T) if obj.updates else scores.tr
        estimates[k] = y
        results[k] = dict(**scores(y), updates=obj.updates, degrees=obj.p.deadband)
    print(
        kind,
        *[
            (
                round(results[k]["ape"], 3),
                round(results[k]["fixed"], 3),
                round(results[k]["last"], 3),
            )
            for k in policies
        ],
        flush=True,
    )
    if pace:
        np.savez_compressed(
            tag.with_suffix(".npz"), **estimates, ms=np.array(timings) * 1000
        )
        tag.with_suffix(".json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for k in (
        "original",
        "blur",
        "exposure",
        "occluded",
        "far",
        "near",
        "sparse10",
        "sparse30",
        "gap_turn",
        "mismatch",
        "depth_noise",
        "error_left",
        "error_right",
    ):
        if time.time() + 215 > int(sys.argv[1]):
            break
        run(k, True)
