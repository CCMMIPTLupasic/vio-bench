"""Replay both optional CPU inputs, same settings for each archive."""

import json
import sys
import time
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.night.clocked import ClockedLocalizer
from tools.route_map.night.dual import Navigation
from tools.route_map.night.scoring import Scores
from tools.route_map.night.transfer import P, load


def run(n, pace=True, variant="original"):
    from tools.route_map.night.protocol import perturb
    from tools.route_map.night.weather import plane_depth

    full = np.loadtxt(n + "_balancedpace.txt")
    tr = full[:, :8]
    _, idx, K, T, offset = load(n)
    clock = full[:, 9]
    selected = set(idx[idx % 8 == 0])
    schedule = {int(i): int(j) for j, i, t in np.load(n + "_replay.npz")["out"][:, :3]}
    out = tr.copy()
    model = ClockedLocalizer(n)
    timers = []
    with ZipFile(n + "_images.zip") as archive, Navigation(K, T, model) as system:
        a = time.monotonic()
        for i, x in enumerate(tr):
            due = a + clock[i] - clock[0]
            if pace:
                time.sleep(max(0, due - time.monotonic()))
            t = time.monotonic()
            gray = depth = None
            if i in selected or i in schedule:
                gray = cv2.imdecode(
                    np.frombuffer(archive.read(str(i + offset) + ".jpg"), "B"), 0
                )
                if i in selected:
                    depth = cv2.imdecode(
                        np.frombuffer(archive.read(str(i + offset) + ".png"), "B"), -1
                    )
                if variant in ("exposure", "blur", "occluded"):
                    gray = perturb(gray, variant, i)
                    if variant == "occluded" and depth is not None:
                        depth[: int(0.32 * len(depth))] = 0
                elif variant == "sparse" and depth is not None:
                    depth[np.random.default_rng(i + 2026).random(depth.shape) > 0.1] = 0
                elif variant == "plane" and depth is not None:
                    depth = plane_depth(depth.shape, K, 0.0, 1.0)
                elif variant == "no_depth":
                    depth = None
            t2 = time.monotonic()
            out[i] = system.update(
                x, gray, depth, i in schedule, schedule.get(i, 0) + 1000
            )
            end = time.monotonic()
            timers.append(
                [
                    t - due,
                    t2 - t,
                    end - t2,
                    system.rows.updates,
                    system.route.n,
                    system.row_count,
                ]
            )

    def ms(x):
        return (
            np.percentile(np.array(x) * 1.0e3, [50, 95, 99, 100]).tolist()
            if len(x)
            else None
        )

    h = np.array(timers)
    assert np.array_equal(out[:, 0], tr[:, 0]) and np.isfinite(out).all()
    if system.mode is None:
        np.testing.assert_array_equal(out, tr)
    s = Scores(n)
    info = dict(
        mode=system.mode,
        poses=len(out),
        nobs=system.row_count,
        queries=system.submitted,
        skipped=system.skipped,
        stale=system.stale,
        polls=system.polls,
        hits=system.route.n,
        steering=system.rows.updates,
        elapsed=end - a,
        pace=pace,
        main_ms=ms(h[:, 2]),
        sample_ms=ms(h[sorted(selected), 2]),
        worker_ms=ms(model.elapsed),
        lag_ms=ms(h[:, 0]),
        base=s(tr),
        corrected=s(out),
    )
    print(
        n,
        variant,
        system.mode,
        info["steering"],
        info["hits"],
        info["skipped"],
        info["base"]["ape"],
        info["corrected"]["ape"],
        flush=True,
    )
    tag = P / (
        ("dual_" if pace else "dry_")
        + n
        + ("" if variant == "original" else "_" + variant)
    )
    np.savez_compressed(tag.with_suffix(".npz"), out=out, timers=h)
    tag.with_suffix(".json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if sys.argv[1] == "dry":
        run("rosario", False)
    else:
        for variant in sys.argv[2:] or ["original"]:
            if variant not in (
                "original",
                "exposure",
                "blur",
                "occluded",
                "sparse",
                "plane",
                "no_depth",
            ):
                raise ValueError(variant)
            for n in ("rosario", "summer", "winter", "m3ed", "garden", "park"):
                suffix = "" if variant == "original" else "_" + variant
                if (P / f"dual_{n}{suffix}.json").exists():
                    continue
                if time.time() + 420 > int(sys.argv[1]):
                    sys.exit()
                run(n, True, variant)
