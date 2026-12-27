"""Short wall-clock smoke test of the map worker on archived ROVER frames."""

import json
from pathlib import Path
from time import perf_counter, sleep
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.stream import RouteFeedback


def run(name):
    tr = np.loadtxt(name + "_balancedpace.txt")[:, :8]
    rows = np.load(name + "_replay.npz")["out"]
    # Select a 24 s excerpt by timestamp. Never read the saved localization answers.
    ids = {int(i): int(j) for j, i, t in rows[:, :3] if 210 <= t - tr[0, 0] < 234}
    a = min(ids)
    with ZipFile(name + "_images.zip") as archive:
        images = {
            i: cv2.imdecode(np.frombuffer(archive.read(str(i) + ".jpg"), "B"), 0)
            for i in ids
        }
    timings = []
    poses = []
    times = []
    with RouteFeedback.load(name + "_portable.npz") as feedback:
        start = perf_counter()
        for i in range(a, max(ids) + 9):
            delta = tr[i, 0] - tr[a, 0]
            sleep(max(0, start + delta - perf_counter()))
            before = perf_counter()
            poses.append(feedback.update(tr[i], images.get(i), ids.get(i, 0) + 1000))
            timings.append(perf_counter() - before)
            times.append(before - start - delta)
        result = dict(
            n=len(poses),
            frames=len(ids),
            submitted=feedback.submitted,
            skipped=feedback.skipped,
            stale=feedback.stale,
            updates=feedback.updates,
            ms=np.percentile(np.array(timings) * 1000, [50, 95, 100]).tolist(),
            max_schedule_ms=1000 * max(times),
        )
    src = tr[a : a + len(poses)]
    poses = np.stack(poses)
    np.testing.assert_array_equal(src[:, 4:], poses[:, 4:])
    assert np.all(
        np.linalg.norm(np.diff(poses[:, 1:4] - src[:, 1:4], axis=0), axis=1)
        <= np.diff(src[:, 0]) * 0.06 + 1e-8
    )
    np.savetxt(name + "_paced.txt", poses, fmt="%.17g")
    return result


if __name__ == "__main__":
    cv2.setNumThreads(1)
    results = {n: run(n) for n in ("park", "garden")}
    print(results)
    Path("paced.json").write_text(json.dumps(results, indent=2))
