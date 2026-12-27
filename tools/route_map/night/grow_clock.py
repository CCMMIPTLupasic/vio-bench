"""One acquisition clock. No prebuilt 3D map or precomputed query features."""

import json
import resource
import sys
from dataclasses import replace
from time import monotonic, sleep, time
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.night.dual import Navigation
from tools.route_map.night.growing import Growing
from tools.route_map.night.protocol import perturb
from tools.route_map.night.scoring import Scores
from tools.route_map.night.terra import P


def run(name, kind, variant="original", pace=True):
    full = np.loadtxt(name + "_balancedpace.txt")
    tr = full[:, :8]
    z = np.load(name + "_cam.npz")
    offset = z["ids"][0]
    clock = full[:, 9]
    K, T = z["K"], z["T"]
    model = Growing(K, T, kind)
    out = tr.copy()
    distance = 0.0
    marks = []
    with ZipFile(name + "_images.zip") as f, Navigation(K, T, model) as system:
        system.route.cfg = replace(system.route.cfg, relative_gate=True)
        start = monotonic()
        for i, x in enumerate(tr):
            due = start + clock[i] - clock[0]
            if pace:
                sleep(max(0, due - monotonic()))
            t = monotonic()
            if i:
                distance += np.linalg.norm(x[1:4] - tr[i - 1, 1:4])
            if i % 8 == 0:
                g, d = [
                    cv2.imdecode(np.frombuffer(f.read(str(i + offset) + s), "B"), -1)
                    for s in (".jpg", ".png")
                ]
                g = perturb(g, variant, i)
                if variant == "occluded":
                    d[: int(0.32 * len(d))] = 0
                out[i] = system.update(x, g, d, True, i // 8 + 1000, travel=distance)
                if not pace and system.future is not None:
                    system.future.result()
            else:
                out[i] = system.update(x)
            marks.append(
                [
                    t - due,
                    monotonic() - t,
                    system.route.n,
                    system.rows.updates,
                    system.skipped,
                ]
            )
    assert np.array_equal(tr[:, 0], out[:, 0])
    if not system.mode:
        np.testing.assert_array_equal(out, tr)
    s = Scores(name)
    q = np.array(model.stats)
    m = np.array(marks)
    info = dict(
        name=name,
        kind=kind,
        variant=variant,
        mode=system.mode,
        poses=len(out),
        submissions=system.submitted,
        skipped=system.skipped,
        stale=system.stale,
        updates=system.route.n,
        rows=system.rows.updates,
        elapsed=monotonic() - start,
        pace=pace,
        worker_ms=np.percentile(q[:, 8] * 1000, [50, 95, 100]).tolist(),
        main_ms=np.percentile(m[::8, 1] * 1000, [50, 95, 100]).tolist(),
        max_map=int(q[:, 2].max()),
        valid=int(q[:, 3].sum()),
        triangulated=int(q[:, 4].sum()),
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        base=s(tr),
        corrected=s(out),
    )
    print(
        name,
        kind,
        variant,
        info["mode"],
        system.submitted,
        system.skipped,
        system.stale,
        system.route.n,
        system.rows.updates,
        info["corrected"]["ape"],
        info["worker_ms"],
        flush=True,
    )
    if pace:
        path = P / f"grow_{name}_{kind}_{variant}"
        np.savez_compressed(path.with_suffix(".npz"), out=out, marks=m, stats=q)
        path.with_suffix(".json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if sys.argv[1] == "dry":
        run("summer", "mix", pace=False)
    else:
        for kind, variant in [
            ("mix", "original"),
            ("stereo", "original"),
            ("tri", "original"),
            ("mix", "blur"),
            ("mix", "exposure"),
            ("mix", "occluded"),
        ]:
            for n in ("park", "garden", "rosario", "summer", "winter", "m3ed"):
                if (P / f"grow_{n}_{kind}_{variant}.json").exists():
                    continue
                if time() + 425 > int(sys.argv[1]):
                    sys.exit()
                run(n, kind, variant)
