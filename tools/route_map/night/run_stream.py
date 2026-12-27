"""Offline driver for the causal CPU module. No reference trajectory required.

Use a separate output directory. Input images are indexed by zero-based pose
number plus --offset. PNGs encode inverse depth in 1/4000 per metre.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.localizer import Localizer
from tools.route_map.night.dual import Navigation
from tools.route_map.night.growing import Growing


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--poses",
        type=Path,
        required=True,
        help="TUM t x y z qx qy qz qw, optional extra columns",
    )
    parser.add_argument(
        "--images", type=Path, required=True, help="ZIP of i.jpg and optionally i.png"
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        required=True,
        help="NPZ with K and camera-to-body transform T",
    )
    parser.add_argument(
        "--map", type=Path, help="Optional frozen map in the same frame as the odometry"
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New directory for corrected.tum and diagnostics",
    )
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--kind", choices=["mix", "stereo", "tri"], default="mix")
    parser.add_argument(
        "--clock",
        type=int,
        default=0,
        help="Zero-based publication-time column in seconds",
    )
    parser.add_argument(
        "--serial",
        action="store_true",
        help="Wait for each map job and skip real-time sleeps",
    )
    return parser.parse_args()


def run(args):
    with np.load(args.calibration, allow_pickle=False) as data:
        K, T = data["K"], data["T"]
    full = np.loadtxt(args.poses, ndmin=2)
    if (
        full.shape[1] < 8
        or args.clock < 0
        or args.clock >= full.shape[1]
        or args.stride < 1
    ):
        raise ValueError("Check TUM columns and stride")
    poses = full[:, :8]
    clock = full[:, args.clock]
    if len(poses) == 0 or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
        raise ValueError("Invalid playback clock")
    model = Localizer(args.map) if args.map else Growing(K, T, args.kind)
    if args.map:
        np.testing.assert_allclose(model.K, K)
        np.testing.assert_allclose(model.T, T)
    args.out.mkdir(parents=True, exist_ok=False)
    distance = 0.0
    marks = []
    out = poses.copy()
    with ZipFile(args.images) as z, Navigation(K, T, model) as nav:
        nav.route.cfg = replace(nav.route.cfg, relative_gate=True)
        a = time.monotonic()
        for i, x in enumerate(poses):
            if not args.serial:
                time.sleep(max(0, a + (clock[i] - clock[0]) - time.monotonic()))
            t = time.monotonic()
            if i:
                distance += np.linalg.norm(poses[i - 1, 1:4] - x[1:4])
            gray = depth = travel = None
            lookup = False
            if i % args.stride == 0:

                def read(s):
                    key = str(i + args.offset) + s
                    if key not in z.NameToInfo:
                        return None
                    arr = cv2.imdecode(np.frombuffer(z.read(key), "B"), -1)
                    if arr is None:
                        raise ValueError("Cannot decode " + key)
                    return arr

                gray = read(".jpg")
                if gray is not None:
                    depth = read(".png")
                    if depth is None and not args.map and args.kind == "tri":
                        depth = np.zeros(gray[::3, ::3].shape, np.uint16)
                    lookup = bool(args.map or depth is not None)
                    if lookup and not args.map:
                        travel = distance
            out[i] = nav.update(
                x, gray, depth, lookup, i // args.stride + 1000, travel=travel
            )
            if args.serial and nav.future is not None:
                nav.future.result()
            marks.append(
                [
                    i,
                    int(lookup),
                    nav.submitted,
                    nav.skipped,
                    nav.stale,
                    nav.route.n,
                    nav.rows.updates,
                    time.monotonic() - t,
                ]
            )
    elapsed = time.monotonic() - a
    np.testing.assert_array_equal(out[:, 0], poses[:, 0])
    if not np.isfinite(out).all():
        raise ValueError("Invalid output")
    np.savetxt(args.out / "corrected.tum", out, fmt="%.17g")
    np.savetxt(
        args.out / "trace.csv",
        marks,
        delimiter=",",
        header="frame,eligible,submitted,skipped,stale,map_updates,row_updates,seconds",
        comments="",
        fmt=["%d"] * 7 + ["%.9g"],
    )
    result = dict(
        poses=len(out),
        mode=nav.mode,
        serial=args.serial,
        seconds=elapsed,
        submitted=nav.submitted,
        skipped=nav.skipped,
        stale=nav.stale,
        map_updates=nav.route.n,
        row_updates=nav.rows.updates,
    )
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    run(parse())
