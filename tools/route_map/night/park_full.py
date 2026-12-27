"""One session with 3900 archived TWIG poses followed by 480 local RGB-D PnP steps.

No new TWIG estimates are produced. At the transition we have image 3896 and the
last three TWIG poses, but not their stereo images. The first fallback pose uses
the latest available image and its corresponding raw pose.
"""

import json
import sys
import time
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.evaluate import align, get_align, matched, rmse, sensor
from tools.route_map.localizer import Localizer
from tools.route_map.mapper import camera_to_body, frames_to_camera
from tools.route_map.night.bridge import P, frame, move
from tools.route_map.night.dual import Navigation


def score(out):
    tr, gt, l, R, b = get_align("park")
    ids, truth = matched(gt, out[:, 0])
    x = sensor(out[ids, 1:8], l)
    e = np.linalg.norm(np.einsum("ij,jk->ik", x, R) + b - truth, axis=1)
    result = {}
    for name, q in [
        ("prefix", ids < len(tr)),
        ("tail", ids >= len(tr)),
        ("all", ids >= 0),
    ]:
        a, c = align(x[q], truth[q])
        result[name] = dict(
            n=int(q.sum()),
            fixed=rmse(e[q]),
            fixed_p95=np.percentile(e[q], 95),
            fixed_last=e[q][-1],
            ape=rmse(
                np.linalg.norm(np.einsum("ij,jk->ik", x[q], a) + c - truth[q], axis=1)
            ),
        )
    return result, ids, truth, e


def run(stride, phase=0, relative=False):
    tr = np.loadtxt("park_balancedpace.txt")[:, :8]
    tail = np.loadtxt("park_tail.txt", dtype="int64")
    assert np.array_equal(tail[:, 0], np.arange(len(tr), len(tr) + 480))
    times = np.r_[tr[:, 0], tail[:, 1] * 1.0e-9]
    assert np.min(np.diff(times)) > 0.0
    model = Localizer("park_portable.npz")
    schedule = {int(i): int(j) for j, i, t in np.load("park_replay.npz")["out"][:, :3]}
    diag = []
    out = []
    raw = []
    with (
        ZipFile("park_images.zip") as old,
        ZipFile("tail_images.zip") as extra,
        Navigation(model.K, model.T, model) as system,
    ):
        if relative:
            from dataclasses import replace

            system.route.cfg = replace(system.route.cfg, relative_gate=True)
        start = time.monotonic()
        for i, t in enumerate(times):
            due = start + (t - times[0])
            time.sleep(max(0, due - time.monotonic()))
            tick = time.monotonic()
            gray = d = None
            if i < len(tr):
                pose = tr[i]
                lookup = i in schedule
                seed = schedule.get(i, 0) + 1000
                if lookup or i % 8 == 0:
                    gray, d = frame(i, old, extra)
                if i == 3896:
                    prev = (gray, d)
                    r, p = frames_to_camera(pose[None], model.T)
                    r = r[0]
                    p = p[0]
                support = 0
            else:
                gray, d = frame(i, old, extra)
                cv2.setRNGSeed(i)
                cur = (gray, d)
                value = move(prev, cur, model.K)
                if value is None:
                    raise RuntimeError("No valid local pose at " + str(i))
                R, x, support, *_ = value
                p = p + r @ x
                r = r @ R
                pose = np.r_[t, camera_to_body(r, p, model.T)]
                prev = cur
                lookup = stride > 0 and (i - len(tr)) % stride == phase
                seed = i
            raw.append(pose.copy())
            out.append(system.update(pose, gray, d, lookup, seed))
            diag.append(
                [
                    time.monotonic() - tick,
                    time.monotonic() - due,
                    support,
                    system.route.n,
                    system.route.nr,
                    system.submitted,
                    system.skipped,
                    system.stale,
                ]
            )
    out = np.asarray(out)
    raw = np.asarray(raw)
    q = np.array(diag)
    np.testing.assert_array_equal(times, out[:, 0])
    assert np.isfinite(out).all()
    result, ids, truth, e = score(out)
    result["input"] = score(raw)[0]
    result.update(
        stride=stride,
        phase=phase,
        seconds=time.monotonic() - start,
        poses=len(out),
        updates=system.route.n,
        skipped=system.skipped,
        stale=system.stale,
        ms=np.percentile(q[len(tr) :, 0] * 1.0e3, [50, 95, 100]).tolist(),
        over100=int((q[:, 1] > 0.10).sum()),
        step=np.linalg.norm(out[len(tr), 1:4] - out[len(tr) - 1, 1:4]),
    )
    tag = "relative" if relative else "full"
    target = P / f"{tag}_{stride}_{phase}"
    np.savez_compressed(
        target.with_suffix(".npz"),
        out=out,
        raw=raw,
        ids=ids,
        truth=truth,
        error=e,
        diag=q,
    )
    target.with_suffix(".json").write_text(json.dumps(result, indent=2))
    if stride == 3 and phase == 0:
        np.savetxt(P / f"park_hybrid_{tag}_4380.tum", out, fmt="%.17g")
        np.savetxt(
            P / f"park_hybrid_{tag}_sources.csv",
            np.c_[
                np.arange(len(out)),
                times,
                np.arange(len(out)) >= len(tr),
                q[:, 2],
                q[:, 3],
            ],
            delimiter=",",
            header="frame,seconds,fallback,local_inliers,cumulative_map_updates",
            comments="",
            fmt=["%d", "%.9f", "%d", "%d", "%d"],
        )
    print(
        stride,
        phase,
        result["tail"],
        result["all"],
        result["step"],
        system.skipped,
        flush=True,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    relative = "--relative" in sys.argv
    tag = "relative" if relative else "full"
    for stride, phase in ((3, 0), (0, 0), (8, 0), (3, 1), (3, 2)):
        if time.time() + 460 > int(sys.argv[1]):
            break
        if not (P / f"{tag}_{stride}_{phase}.json").exists():
            run(stride, phase, relative)
