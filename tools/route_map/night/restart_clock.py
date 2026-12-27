"""Fresh unshared image search for each reset. Only local poses exist until lock."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.localizer import Localizer, row
from tools.route_map.night.protocol import perturb
from tools.route_map.night.restart_study import P, Restart, local, summary


def trial(name, model, archive, poses, ids, condition, start, end, j):
    clock = poses[:, 0]
    x = local(poses, start, j + 900)
    state = Restart()
    out = np.full_like(x, np.nan)
    pending = None
    k = None
    skipped = 0
    rows = []
    ready = []
    timers = []

    def lookup(i):
        im = cv2.imdecode(np.frombuffer(archive.read(str(i) + ".jpg"), "B"), 0)
        gray = perturb(im, condition if condition != "wrong" else "original", i)
        return model.locate(gray, i // 8 + 1000)

    with ThreadPoolExecutor(1) as pool:
        a = time.monotonic()
        for i in range(start, end):
            due = a + (clock[i] - clock[start])
            time.sleep(max(0, due - time.monotonic()))
            if pending is not None and pending.done():
                answer = row(k // 8, k, clock[k], pending.result())
                state.push(x[k], answer, clock[i])
                rows.append(answer)
                ready.append(i)
                pending = None
            if i in ids:
                if pending is not None:
                    skipped += 1
                else:
                    k = i
                    pending = pool.submit(lookup, i)
            v = state.step(x[i])
            if v is not None:
                out[i] = v
            timers.append(time.monotonic() - due)
        if pending is not None:
            pending.result()
    return out, rows, ready, skipped, timers


def run(name, condition, deadline, kind="live"):
    from tools.route_map.night.neighbors import Neighborhood

    tag = P / f"reset_{kind}_{name}_{condition}"
    if tag.with_suffix(".json").exists():
        return True
    ref = ("garden" if name == "park" else "park") if condition == "wrong" else name
    model = (
        Localizer(ref + "_portable.npz")
        if kind == "live"
        else Neighborhood(ref + "_portable.npz", spatial=kind == "spatial")
    )
    tr = np.loadtxt(name + "_balancedpace.txt")[:, :8]
    schedule = np.load(name + "_replay.npz")["out"]
    ids = set(schedule[:, 1].astype(int))
    starts = np.arange(schedule[0, 2], tr[-1, 0] - 30 + 0.01, 10.0)
    tests = []
    with ZipFile(name + "_images.zip") as f:
        for j, t in enumerate(starts):
            case = P / f"reset_{kind}_{name}_{condition}_{j}.npz"
            start, end = tr[:, 0].searchsorted([t, t + 30])
            if not case.exists():
                if time.time() + 35 > deadline:
                    return False
                out, obs, ready, skipped, timers = trial(
                    name, model, f, tr, ids, condition, start, end, j
                )
                np.savez_compressed(
                    case,
                    out=out[start:end],
                    obs=obs,
                    ready=ready,
                    skipped=skipped,
                    timers=timers,
                )
            # All scoring is done after the session is closed.
            from tools.route_map.evaluate import get_align, matched, rmse, sensor

            z = np.load(case)
            data = z["out"]
            _, gt, l, R, b = get_align(name)
            which, y = matched(gt, tr[:, 0])
            ok = np.isfinite(data[:, 0])
            use = np.flatnonzero((which >= start) & (which < end))
            use = use[ok[which[use] - start]]

            def error(d):
                p = sensor(d[which[use] - start, 1:], l)
                return np.linalg.norm(np.einsum("ij,jk->ik", p, R) + b - y[use], axis=1)

            rec = dict(
                index=j,
                start=int(start),
                end=int(end),
                available=int(end - start),
                poses=int(ok.sum()),
                lock=bool(ok.any()),
                latency=float(data[ok][0, 0] - tr[start, 0]) if ok.any() else None,
                paired=len(use),
                skipped=int(z["skipped"]),
                polls=len(z["ready"]),
                late_ms=float(np.max(z["timers"]) * 1.0e3),
            )
            if len(use):
                e = error(data)
                rec.update(
                    base=rmse(error(tr[start:end])),
                    rmse=rmse(e),
                    worst=e.max(),
                    first=e[0],
                )
            tests.append(rec)
    s = summary(tests)
    s.update(
        tests=tests,
        queries=sum(d["polls"] for d in tests),
        skipped=sum(d["skipped"] for d in tests),
    )
    tag.with_suffix(".json").write_text(json.dumps(s, indent=2))
    print(
        name,
        condition,
        s["locks"],
        s["trials"],
        s["latency"],
        s["rmse"],
        s["skipped"],
        flush=True,
    )
    return True


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for kind in sys.argv[2:] or ["live"]:
        if kind not in ("live", "spatial", "descriptor"):
            raise ValueError(kind)
        for c in ("original", "wrong", "blur", "exposure", "occluded"):
            for name in ("park", "garden"):
                if not run(name, c, int(sys.argv[1]), kind):
                    sys.exit()
