"""Public ROS1 bag byte-range sampler. Read only paired depth + left IR chunks."""

import subprocess
import sys
from time import sleep, time

import numpy as np
from tools.route_map.night.v2reader import P, directory, parse, typestore

URL = "https://huggingface.co/datasets/cifasis-conicet/rosariov2/resolve/main/sequences/2023-12-22-13-14-16.compressed.bag"


def segments(chunks, first=1, period=2, depth=34, left=35):
    centers = np.array([c.start_time for c in chunks])
    t0 = chunks[0].start_time
    opts = np.array(
        [
            i
            for i in range(len(chunks) - 2)
            if depth in chunks[i].connection_counts
            and left in chunks[i + 1].connection_counts
            and chunks[i + 2].pos - chunks[i].pos < 1000000
        ]
    )
    for key in range(first, int((centers[-1] - t0) * 1.0e-9), period):
        times = abs(centers[opts] - (key * 10**9 + t0))
        i = opts[np.argmin(times)]
        if min(times) < 500000000:
            yield key, chunks[i].pos, chunks[i + 2].pos


def get(i, start, end, cons, dest, url=URL, depth=34, left=35):
    cmd = [
        "curl",
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--range",
        f"{start}-{end - 1}",
        "--max-filesize",
        "1000000",
        "--max-time",
        "40",
        url,
    ]
    for wait in (0, 10, 60, 180):
        if wait:
            sleep(wait)
        p = subprocess.run(cmd, capture_output=True)
        if p.returncode == 0 and len(p.stdout) == end - start:
            break
        print("retry", i, p.returncode, len(p.stdout), flush=True)
    else:
        raise RuntimeError("No valid partial response")
    chunk = dest / f"{i}.partial"
    chunk.write_bytes(p.stdout)
    pair = {}
    for c, t, b in parse(chunk):
        if c in (depth, left):
            x = typestore.deserialize_ros1(b, cons[c].msgtype)
            assert x.encoding == ("16UC1" if c == depth else "mono8")
            stamp = x.header.stamp.sec * 10**9 + x.header.stamp.nanosec
            pair[c] = (
                stamp,
                x.data.view("<u2" if c == depth else "B").reshape(720, 1280),
            )
    chunk.unlink()
    if pair[depth][0] != pair[left][0]:
        (dest / f"{i}.skipped").write_text("different timestamps")
        return False
    # Lossless samples on the 3-pixel grid used by the row estimator.
    d = pair[depth][1][::3, ::3]
    a = pair[left][1][::3, ::3]
    target = dest / f"{i}.npz"
    np.savez_compressed(target, stamp=pair[depth][0], mm=d, ir=a)
    return True


if __name__ == "__main__":
    dest = P / "v2"
    dest.mkdir(exist_ok=True)
    cons, chunks = directory()
    items = list(segments(chunks))
    print("planned", len(items), sum(e - s for _, s, e in items), flush=True)
    done = 0
    for i, start, end in items:
        if (dest / f"{i}.npz").exists() or (dest / f"{i}.skipped").exists():
            continue
        if time() > int(sys.argv[1]):
            break
        done += int(get(i, start, end, cons, dest))
        if done % 25 == 0:
            print(i, done, flush=True)
        sleep(1)
