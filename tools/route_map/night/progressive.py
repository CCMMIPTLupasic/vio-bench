"""One continuous Park replay with no initial map, then odometry unavailable.
Stop adding geometry on fallback to avoid corrupting the reference."""

import json
import sys
import time
from dataclasses import replace
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.night.anchor import Anchor
from tools.route_map.night.bridge import P, frame
from tools.route_map.night.dual import Navigation
from tools.route_map.night.growing import Growing
from tools.route_map.night.park_full import score


class LiveMap(Growing):
    def locate(self, gray, seed, pose, depth, distance):
        return super().locate(gray, seed, pose, depth, distance, store=seed < 3900)


def run(kind, step, phase):
    tr = np.loadtxt("park_balancedpace.txt")[:, :8]
    tail = np.loadtxt("park_tail.txt", dtype="int64")
    assert np.array_equal(tail[:, 0], np.arange(len(tr), len(tr) + 480))
    times = np.r_[tr[:, 0], tail[:, 1] * 1.0e-9]
    z = np.load("park_cam.npz")
    model = LiveMap(z["K"], z["T"], kind)
    marks = []
    out = []
    raw = []
    distance = 0.0
    with (
        ZipFile("park_images.zip") as old,
        ZipFile("tail_images.zip") as extra,
        Navigation(model.K, model.T, model) as system,
    ):
        system.route.cfg = replace(system.route.cfg, relative_gate=True)
        a = time.monotonic()
        for i, t in enumerate(times):
            due = a + (t - times[0])
            time.sleep(max(0, due - time.monotonic()))
            tick = time.monotonic()
            gray = d = None
            if i < len(tr):
                pose = tr[i]
                support = 0
                lookup = i % 8 == 0
                if lookup:
                    gray, d = frame(i, old, extra)
                if i == 3896:
                    tracker = Anchor((gray, d), pose, model.K, model.T, 1)
            else:
                gray, d = frame(i, old, extra)
                cv2.setRNGSeed(i)
                pose, support, _ = tracker.step((gray, d), t)
                lookup = step > 0 and (i - len(tr)) % step == phase
            if raw:
                distance += np.linalg.norm(pose[1:4] - raw[-1][1:4])
            raw.append(pose.copy())
            out.append(
                system.update(
                    pose, gray, d, lookup, i, travel=distance if lookup else None
                )
            )
            marks.append(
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
    q = np.array(marks)
    np.testing.assert_array_equal(times, out[:, 0])
    assert np.isfinite(out).all()
    result, ids, truth, e = score(out)
    result["input"] = score(raw)[0]
    result.update(
        kind=kind,
        stride=step,
        phase=phase,
        seconds=time.monotonic() - a,
        poses=len(out),
        updates=system.route.n,
        skipped=system.skipped,
        stale=system.stale,
        ms=np.percentile(q[len(tr) :, 0] * 1.0e3, [50, 95, 100]).tolist(),
        over100=int((q[:, 1] > 0.10).sum()),
        step=np.linalg.norm(out[len(tr), 1:4] - out[len(tr) - 1, 1:4]),
    )
    target = P / f"progress_{kind}_{step}_{phase}"
    np.savez_compressed(
        target.with_suffix(".npz"),
        out=out,
        raw=raw,
        ids=ids,
        truth=truth,
        error=e,
        diag=q,
        stats=model.stats,
    )
    target.with_suffix(".json").write_text(json.dumps(result, indent=2))
    if kind == "mix" and step == 3 and phase == 0:
        np.savetxt(P / "park_growing_4380.tum", out, fmt="%.17g")
        np.savetxt(
            P / "park_growing_sources.csv",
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
        kind,
        step,
        phase,
        result["tail"]["fixed"],
        result["tail"]["fixed_last"],
        result["all"]["ape"],
        result["step"],
        system.skipped,
        flush=True,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for k, s, p in [
        ("mix", 3, 0),
        ("mix", 0, 0),
        ("mix", 8, 0),
        ("mix", 3, 1),
        ("mix", 3, 2),
        ("stereo", 3, 0),
        ("tri", 3, 0),
    ]:
        if time.time() + 445 > int(sys.argv[1]):
            break
        if not (P / f"progress_{k}_{s}_{p}.json").exists():
            run(k, s, p)
