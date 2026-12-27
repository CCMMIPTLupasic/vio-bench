"""Prespecified stress tests for the structural direction estimator on cached CPU inputs."""

import json
import sys
import time
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.night.lowcrop import estimate, sample
from tools.route_map.night.protocol import perturb
from tools.route_map.night.scoring import Scores
from tools.route_map.night.steer import Policy, RowDirection
from tools.route_map.night.terra import P
from tools.route_map.night.transfer import body, load

FINAL = Policy(support=2, gain=0.7)
KINDS = (
    "brightness",
    "height",
    "plane",
    "flat",
    "exposure",
    "blur",
    "occluded",
    "sparse10",
    "sparse30",
    "depth_noise",
    "gap_turn",
    "loss50",
    "loss75",
    "near",
    "far",
    "wide",
    "narrow",
    "error_left",
    "error_right",
    "delay_2",
    "delay_5",
)


def plane_depth(shape, K, slope=-0.13, h=1.1):
    y = np.arange(shape[0]) * 3
    return (
        np.tile(
            np.maximum(0, (y - K[1, 2]) / K[1, 1] - slope)[:, None] * 4000 / h,
            (1, shape[1]),
        )
        .round()
        .astype("uint16")
    )


def feature(im, d, K, i, kind):
    rng = np.random.default_rng(1083 + i)
    if kind == "plane":
        d = plane_depth(d.shape, K)
    if kind == "flat":
        d = plane_depth(d.shape, K, 0.0, 1.0)
    if kind in ("exposure", "blur", "occluded"):
        im = perturb(im, kind, i)
    if kind in ("sparse10", "sparse30"):
        d = np.where(rng.random(d.shape) < (0.10 if kind == "sparse10" else 0.30), d, 0)
    if kind == "depth_noise":
        d = np.where(
            d > 0, np.maximum(0, d + rng.normal(0, 4000 * 0.5 / 41.464, d.shape)), 0
        )
    if kind == "near":
        d = np.where(d > 4000 / 3.0, d, 0)
    if kind == "far":
        d = np.where(d < 4000 / 3.0, d, 0)
    if kind in ("wide", "narrow"):
        d = d * (1.1 if kind == "wide" else 0.9)
    if kind in ("error_left", "error_right"):
        K = K.copy()
        K[0, 2] += 5 if kind == "error_left" else -5
    p, r = sample(im, d, K)
    return estimate(
        p,
        r,
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 0.0]),
        "height" if kind == "height" else "brightness",
    )


def run(kind, pace=False):
    tr, idx, K, T, off = load("rosario")
    clock = np.loadtxt("rosario_balancedpace.txt")[:, 9]
    obj = RowDirection(FINAL)
    out = tr.copy()
    diag = []
    timing = []
    t0 = time.monotonic()
    rows = []
    delay = {"delay_2": 2, "delay_5": 5}.get(kind, 0)
    rng = np.random.default_rng(1797)
    with ZipFile(P / "rosario_dense.zip") as f:
        for i, x in enumerate(tr):
            due = t0 + clock[i] - clock[0]
            if pace:
                time.sleep(max(0, due - time.monotonic()))
            t = time.monotonic()
            skip = (
                (kind == "loss50" and rng.random() < 0.5)
                or (kind == "loss75" and rng.random() < 0.75)
                or (kind == "gap_turn" and 170 <= x[0] - tr[0, 0] < 185)
            )
            if skip:
                a = np.full(6, np.nan)
            else:
                im, d = (
                    cv2.imdecode(np.frombuffer(f.read(str(i) + s), "B"), -1)
                    for s in (".jpg", ".png")
                )
                z = time.monotonic()
                a = feature(im, d, K, i, kind)
                timing.append([i, z - t, time.monotonic() - z])
            rows.append(a)
            if delay > 0 and i >= delay:
                obj.observe(tr[i - delay], rows[i - delay])
            out[i] = obj.step(x, a if delay == 0 else None)
            diag.append(
                [
                    obj.angle,
                    obj.target,
                    obj.updates,
                    obj.direction is not None,
                    time.monotonic() - due,
                ]
            )
    elapsed = time.monotonic() - t0
    score = Scores("rosario")
    est = body(out, T) if obj.updates else score.tr
    details = score(est)
    times = np.array(timing)
    tag = "weather_" + kind + ("_paced" if pace else "")
    details.update(
        kind=kind,
        updates=obj.updates,
        yaw=float(np.degrees(obj.angle)),
        duration=elapsed,
        pace=pace,
        ms=np.percentile(times[:, 2] * 1.0e3, [50, 95, 99, 100]).tolist(),
        n=len(times),
    )
    if pace:
        details.update(
            lag_ms=np.percentile(
                np.array(diag)[:, -1] * 1.0e3, [50, 95, 99, 100]
            ).tolist()
        )
    np.savez_compressed(
        P / (tag + ".npz"), out=est, features=rows, diag=diag, timing=timing
    )
    (P / (tag + ".json")).write_text(json.dumps(details, indent=2))
    print(
        time.strftime("%F %T"),
        kind,
        round(details["ape"], 4),
        round(details["common"], 4),
        round(details["last"], 3),
        obj.updates,
        round(details["yaw"], 2),
        flush=True,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    paced = sys.argv[1] == "pace"
    deadline = int(sys.argv[2])
    for n in KINDS:
        if time.time() + 215 > deadline:
            break
        if paced and (P / ("weather_" + n + "_paced.json")).exists():
            continue
        run(n, paced)
