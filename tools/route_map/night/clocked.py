"""Replay archived poses on their actual publication clock. Decode and search at run time."""

import json
import resource
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.evaluate import get_align
from tools.route_map.localizer import Localizer
from tools.route_map.score import metrics
from tools.route_map.stream import RouteFeedback


class ClockedLocalizer:
    def __init__(self, n):
        self.model = Localizer(n + "_portable.npz")
        self.elapsed = []

    def locate(self, gray, seed):
        a = time.monotonic()
        q = self.model.locate(gray, seed)
        self.elapsed.append(time.monotonic() - a)
        return q


def run(n, mode="publication", step=1):
    tr = np.loadtxt(n + "_balancedpace.txt")
    rows = np.load(n + "_replay.npz")["out"]
    schedule = {int(i): int(j) for j, i, t in rows[::step, :3]}
    offset = int(np.load(n + "_cam.npz")["ids"][0])
    clock = tr[:, 9] if mode == "publication" else tr[:, 0]
    assert np.all(np.diff(clock) > 0)
    model = ClockedLocalizer(n)
    out = tr[:, :8].copy()
    a = min(schedule)
    marks = []
    with ZipFile(n + "_images.zip") as archive, RouteFeedback(model) as worker:
        start = time.monotonic()
        for i in range(a, len(tr)):
            when = start + (clock[i] - clock[a])
            time.sleep(max(0, when - time.monotonic()))
            t = time.monotonic()
            im = None
            if i in schedule:
                im = cv2.imdecode(
                    np.frombuffer(archive.read(str(i + offset) + ".jpg"), "B"), 0
                )
            out[i] = worker.update(tr[i, :8], im, schedule.get(i, 0) + 1000)
            end = time.monotonic()
            marks.append(
                [
                    i,
                    t - when,
                    end - t,
                    worker.updates,
                    worker.submitted,
                    worker.skipped,
                    worker.stale,
                ]
            )
    tgt = Path("overnight") / ("clock_" + mode + str(step) + "_" + n)
    np.savez(tgt.with_suffix(".npz"), out=out, marks=marks, elapsed=model.elapsed)
    _, gt, l, R, b = get_align(n)
    assert np.all(
        np.linalg.norm(np.diff((out - tr[:, :8])[:, 1:4], axis=0), axis=1)
        <= np.diff(tr[:, 0]) * 0.06 + 1e-8
    )

    def ms(x):
        return np.percentile(np.array(x) * 1e3, [50, 95, 99, 100]).tolist()

    result = dict(
        n=n,
        clock=mode,
        step=step,
        queries=len(schedule),
        completed=len(model.elapsed),
        skipped=worker.skipped,
        stale=worker.stale,
        updates=worker.updates,
        times=ms(model.elapsed),
        main=ms(np.array(marks)[:, 2]),
        late=ms(np.array(marks)[:, 1]),
        seconds=end - start,
        peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **metrics(out, gt, l, R, b),
    )
    print(result, flush=True)
    tgt.with_suffix(".json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    run(*sys.argv[1:3], step=int(sys.argv[3]))
