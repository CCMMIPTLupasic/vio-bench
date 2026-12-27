"""Tail-only causal publication test. PnP and map search executed at capture cadence."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.evaluate import get_align, matched, rmse, sensor
from tools.route_map.localizer import Localizer, row
from tools.route_map.mapper import camera_to_body, frames_to_camera
from tools.route_map.night.bridge import Config, P, PoseFeedback, frame, move


def run(stride, phase=0):
    z = np.load("park_cam.npz")
    tr = np.loadtxt("park_balancedpace.txt")[:, :8]
    r, p = frames_to_camera(tr[[3896]], z["T"])
    r = r[0]
    p = p[0]
    system = PoseFeedback(Config(gain=0.2))
    loc = Localizer("park_portable.npz")

    def job(i, img):
        t = time.monotonic()
        a = loc.locate(img, i)
        return a, time.monotonic() - t

    poses = []
    stats = []
    events = []
    tail = np.loadtxt("park_tail.txt", dtype="int64")
    dropped = 0
    fut = None
    src = None
    k = None
    with (
        ZipFile("park_images.zip") as old,
        ZipFile("tail_images.zip") as extra,
        ThreadPoolExecutor(1) as pool,
    ):
        prev = frame(3896, old, extra)
        start = time.monotonic()
        for j, (i, ns) in enumerate(tail):
            t = ns * 1.0e-9
            when = start + (ns - tail[0, 1]) * 1.0e-9
            time.sleep(max(0, when - time.monotonic()))
            tick = time.monotonic()
            cv2.setRNGSeed(int(i))
            cur = frame(i, old, extra)
            measurement = move(prev, cur, z["K"])
            if measurement is None:
                raise RuntimeError("No valid relative pose at " + str(i))
            R, x, *diag = measurement
            p = p + r @ x
            r = r @ R
            pose = np.r_[t, camera_to_body(r, p, z["T"])]
            if fut is not None and fut.done():
                a, cost = fut.result()
                fut = None
                if t - src[0] <= 2:
                    system.push(src, row(0, k, src[0], a), t)
                events.append([k, j, cost, t - src[0]])
            if j % stride == phase:
                if fut is None:
                    k = j
                    src = pose.copy()
                    fut = pool.submit(job, int(i), cur[0])
                else:
                    dropped += 1
            poses.append(system.advance(pose))
            stats.append(
                [*diag, time.monotonic() - tick, time.monotonic() - when, system.n]
            )
            prev = cur
        if fut is not None:
            a, cost = fut.result()
            events.append([k, -1, cost, -1])
    tr, gt, l, R, b = get_align("park")
    poses = np.array(poses)
    ids, truth = matched(gt[gt[:, 0] >= poses[0, 0]], poses[:, 0])
    a = np.einsum("ij,jk->ik", sensor(poses[:, 1:8], l), R) + b
    e = np.linalg.norm(a[ids] - truth, axis=1)
    assert np.array_equal(poses[:, 0], tail[:, 1] * 1.0e-9)
    q = np.array(stats)
    r = np.array(events)
    assert len(events) + dropped == len(tail[phase::stride])
    report = dict(
        stride=stride,
        phase=phase,
        poses=len(poses),
        paired=len(e),
        rmse=rmse(e),
        p95=np.percentile(e, 95),
        max=e.max(),
        end=e[-1],
        updates=system.n,
        ms=np.percentile(q[:, 3] * 1e3, [50, 95, 100]).tolist(),
        over100=int((q[:, 4] > 0.1).sum()),
        worker_ms=np.percentile(r[:, 2] * 1e3, [50, 95, 100]).tolist(),
        queries=len(events),
        dropped=dropped,
    )
    path = P / f"continuation_{stride}_{phase}"
    np.savez_compressed(
        path.with_suffix(".npz"),
        poses=poses,
        events=r,
        timers=q,
        ids=ids,
        est=a,
        truth=truth,
        error=e,
    )
    path.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(
        stride, phase, report["rmse"], system.n, dropped, report["over100"], flush=True
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for stride in [3, 5, 8, 2, 10]:
        for phase in range(stride):
            if time.time() + 55 > int(sys.argv[1]):
                sys.exit()
            if not (P / f"continuation_{stride}_{phase}.json").exists():
                run(stride, phase)
