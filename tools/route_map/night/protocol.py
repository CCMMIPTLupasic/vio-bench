"""Rebuild independent prefix maps and replay the held-back part at publication cadence.

Only the map worker and the causal correction run live. No TWIG odometry recomputation.
Bounded workers and per-run outputs allow resuming the study without a daemon.
"""

import json
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.build import make_map
from tools.route_map.fusion import qualified
from tools.route_map.localizer import Localizer, row
from tools.route_map.night.heading import Config, PoseFeedback, normal
from tools.route_map.night.scoring import Scores
from tools.route_map.run import inputs

P = Path("overnight")


def build(n, pct, stride):
    K, T, tr, ts, idx, _, orb = inputs(n)
    data = np.load(n + "_sift.npz")
    uv = np.split(data["rows"], data["cuts"][1:-1])
    d = np.split(data["des"], data["cuts"][1:-1])
    keep = (idx < len(tr) * pct / 1000) & (idx % stride == 0)
    ids = idx[keep]
    feat = [(orb[j], uv[j], d[j]) for j in np.flatnonzero(keep)]
    path = P / f"{n}_{pct}_{stride}_map.npz"
    if not path.exists():
        t = time.monotonic()
        stats = make_map(path, K, T, tr[ids], ids, feat, workers=2)
        stats.update(
            seconds=time.monotonic() - t,
            frames=len(ids),
            last=int(ids[-1]),
            size=path.stat().st_size,
        )
        path.with_suffix(".json").write_text(json.dumps(stats))
    return path


def perturb(im, condition, i):
    if condition == "original":
        return im
    if condition == "blur":
        kernel = np.zeros((13, 13), "f")
        cv2.line(kernel, (0, 4), (12, 8), 1.0)
        return cv2.filter2D(im, -1, kernel / kernel.sum())
    if condition == "exposure":
        rng = np.random.default_rng(i + 321)
        signal = (im.astype("f") / 255) ** 1.55 * 155
        return np.clip(signal + rng.normal(0, 4.0, im.shape), 0, 255).astype("B")
    if condition == "occluded":
        out = im.copy()
        out[: int(im.shape[0] * 0.32)] = 100
        return out
    raise ValueError(condition)


def execute(n, pct, stride, condition, tag, pace=True):
    path = build(n, pct, stride)
    model = Localizer(path)
    tr = np.loadtxt(n + "_balancedpace.txt")
    assert len(tr[0]) >= 10
    last = tr[model.ids[-1], 0]
    axis = normal(tr[model.ids, :8])
    cfgs = dict(map=Config("translation"), rotation=Config(), slow=Config(gain=0.2))
    systems = {k: PoseFeedback(v, axis) for k, v in cfgs.items()}
    est = {k: tr[:, :8].copy() for k in cfgs}
    ids = np.arange(0, len(tr), 8)
    query = ids[tr[ids, 0] - last >= 15]
    selected = set(query)
    published = tr[:, 9]
    assert np.all(np.diff(published) > 0)
    records = []
    steps = []
    timers = []
    skipped = []

    def measure(i):
        t = time.monotonic()
        im = cv2.imdecode(np.frombuffer(archive.read(str(i) + ".jpg"), "B"), 0)
        gray = perturb(im, condition, i)
        a = model.locate(gray, int(i // 8) + 1000)
        return row(i // 8, i, tr[i, 0], a), time.monotonic() - t

    with ZipFile(n + "_images.zip") as archive, ThreadPoolExecutor(1) as pool:
        future = None
        a = query[0] - 1
        start = time.monotonic()
        for i in range(a, len(tr)):
            when = start + (published[i] - published[a])
            if pace:
                time.sleep(max(0, when - time.monotonic()))
            t = time.monotonic()
            if future is not None and (not pace or future.done()):
                answer, duration = future.result()
                j = int(answer[1])
                records.append(answer)
                steps.append([i, duration, tr[i, 0] - tr[j, 0]])
                if tr[i, 0] - tr[j, 0] <= 2:
                    for state in systems.values():
                        state.push(tr[j, :8], answer, tr[i, 0])
                future = None
            if i in selected:
                if future is None:
                    future = pool.submit(measure, i)
                else:
                    skipped.append(i)
            for k, state in systems.items():
                est[k][i] = state.advance(tr[i, :8])
            timers.append([t - when, time.monotonic() - t])
        if future is not None:
            answer, duration = future.result()
            records.append(answer)
            steps.append([-1, duration, -1])
        elapsed = time.monotonic() - start
    assert len(records) + len(skipped) == len(query)
    np.savez_compressed(
        P / (tag + ".npz"),
        rows=records,
        events=steps,
        skipped=skipped,
        timers=timers,
        **est,
    )
    score = Scores(n)
    info = dict(
        dataset=n,
        permille=pct,
        stride=stride,
        condition=condition,
        pace=pace,
        n=len(query),
        completed=len(records),
        accepted=int(sum(map(qualified, records))),
        skipped=len(skipped),
        stale=int(sum(np.array(steps)[:, 2] > 2)),
        elapsed=elapsed,
        peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        timing=np.percentile(np.array(steps)[:, 1] * 1000, [50, 95, 99, 100]).tolist(),
        max_schedule_lag=float(np.max(np.array(timers)[:, 0])),
        base=score(tr[:, :8]),
    )
    for k, out in est.items():
        info[k] = dict(**score(out), n=systems[k].n, nr=systems[k].nr)
    (P / (tag + ".json")).write_text(json.dumps(info, indent=2))
    print(
        time.strftime("%F %T"),
        tag,
        len(query),
        len(skipped),
        info["accepted"],
        *[round(info[k]["ape"], 4) for k in ("base", *est)],
        flush=True,
    )


def cases(stage):
    if stage == "support":
        for pct in (250, 550, 325, 625, 475, 700, 400, 775):
            for stride in (8, 16):
                for n in ("park", "garden"):
                    yield n, pct, stride, "original"
    elif stage == "conditions":
        for c in ("exposure", "blur", "occluded"):
            for pct in (400, 250, 550, 700):
                for stride in (8, 16):
                    for n in ("park", "garden"):
                        yield n, pct, stride, c
    else:
        raise ValueError(stage)


def run(stage, deadline):
    cv2.setNumThreads(1)
    for n, pct, stride, c in cases(stage):
        tag = f"bench_{n}_{pct}_{stride}_{c}"
        if (P / (tag + ".json")).exists():
            continue
        if time.time() + 440 > deadline:
            break
        execute(n, pct, stride, c, tag)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
