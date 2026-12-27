"""Small independent samples of two other Rosario v2 drives from the public CIFASIS registry."""

import json
import subprocess
import sys
from pathlib import Path
from time import sleep, time

import numpy as np
from tools.route_map.night.fetch_v2 import get, segments
from tools.route_map.night.v2nav import decode
from tools.route_map.night.v2reader import (
    Header,
    P,
    RecordType,
    directory,
    parse,
    typestore,
)
from tools.route_map.night.v2study import K, evaluate, generate

SEQS = ["2023-12-22-16-31-08", "2023-12-26-15-10-15"]
ROOT = (
    "https://huggingface.co/datasets/cifasis-conicet/rosariov2/resolve/main/sequences/"
)


def download(path, url, start, end):
    if path.exists() and path.stat().st_size == end - start:
        return
    if end - start > 40000000:
        raise ValueError("metadata cap")
    blob = subprocess.check_output(
        [
            "curl",
            "-LsSf",
            "--retry",
            "2",
            "--max-time",
            "90",
            "--max-filesize",
            "40000000",
            "--range",
            f"{start}-{end - 1}",
            url,
        ]
    )
    assert len(blob) == end - start
    path.write_bytes(blob)


def metadata(name):
    folder = P / name
    folder.mkdir(exist_ok=True)
    spec = {
        Path(q["path"]).name: q["size"] for q in json.loads((P / "v2.json").read_text())
    }
    key = name + ".compressed.bag"
    download(folder / "ros_head.bin", ROOT + key, 0, 8192)
    with (folder / "ros_head.bin").open("rb") as f:
        f.readline()
        pos = Header.read(f, RecordType.BAGHEADER).get_uint64("index_pos")
    download(folder / "ros_index.bag", ROOT + key, pos, spec[key])
    for typ in ("ppk_gnss", "odom_fix"):
        k = name + "_" + typ + ".bag"
        download(folder / ("ros_" + typ + ".bag"), ROOT + k, 0, spec[k])
    cons, c = directory(folder)
    topics = {v.topic: v.id for v in cons}
    depth = topics["/realsense/depth/image_rect_raw"]
    left = topics["/realsense/infra1/image_rect_raw"]
    info = topics["/realsense/infra1/camera_info"]
    download(folder / "ros_first.bin", ROOT + key, c[0].pos, c[5].pos)
    for i, _, a in parse(folder / "ros_first.bin"):
        if i == info:
            m = typestore.deserialize_ros1(a, cons[i].msgtype)
            assert m.width == 1280 and m.height == 720
            np.testing.assert_allclose(m.P.reshape(3, 4)[:, :3], K, atol=0.01)
            break
    else:
        raise ValueError("Camera calibration missing")
    items = list(segments(c, depth=depth, left=left))
    print(name, depth, left, len(items), sum(e - s for _, s, e in items), flush=True)
    assert 20 < len(items) < 1500 and sum(e - s for _, s, e in items) < 940000000
    return folder, cons, items, depth, left


def collect(name, deadline):
    folder, cons, items, depth, left = metadata(name)
    dest = folder / "v2"
    dest.mkdir(exist_ok=True)
    for j, (i, start, end) in enumerate(items):
        if (dest / f"{i}.npz").exists() or (dest / f"{i}.skipped").exists():
            continue
        if time() > deadline:
            return
        get(i, start, end, cons, dest, ROOT + name + ".compressed.bag", depth, left)
        if j % 50 == 0:
            print(name, j, i, flush=True)
        sleep(1)
    decode(folder)
    generate(folder)
    evaluate(folder)


if __name__ == "__main__":
    for name in SEQS:
        if sys.argv[1] == "metadata":
            metadata(name)
        elif sys.argv[1] == "collect":
            collect(name, int(sys.argv[2]))
        else:
            folder = P / name
            decode(folder)
            generate(folder)
            evaluate(folder)
