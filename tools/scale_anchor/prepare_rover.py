"""Recover calibrated ROVER stereo measurements for sparse transfer windows.

Example: python prepare_rover.py park /tmp/m3ed-n30/others --index /tmp/fvio-rover-index.json
Requires the ROVER ZIP64 helpers and raw calibration in vio-dual-lk/tools/rover.
"""

import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import requests
import yaml

from transfer_stereo import schedule, timestamps

NAMES = {"park": "park_summer_2023-07-31", "garden": "garden_large_day_2024-05-29_1"}


def open_archive(name, index, helper, cache):
    helper.curl_range = PartReader()
    if index is None:
        source = helper.make_source(name, "hf")
    else:
        entries = json.loads(index.read_text())
        parts = sorted(
            (entry["path"], entry["size"])
            for entry in entries
            if entry["path"].startswith(name + ".zip.part-")
        )
        if not parts:
            raise ValueError(f"Dataset index has no archive for {name}")
        source = helper.Source(
            [(f"{helper.HF}/resolve/main/{p}", size) for p, size in parts]
        )
    path = cache / f"{name}-members.json"
    if not path.exists():
        _, entries = helper.read_central_directory(source)
        path.write_text(json.dumps(helper.select(entries)))
    return source, json.loads(path.read_text())


def stamp(member):
    seconds, digits = Path(member["name"]).stem.split("_")[-1].split(".")
    return int(seconds) * 10**9 + int(digits.ljust(9, "0")[:9])


def projection(fx, fy, cx, cy):
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def member_end(member):
    return member["off"] + member["csize"] + len(member["name"].encode()) + 1024


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=NAMES)
    parser.add_argument(
        "root", type=Path, help="Contains <dataset>-lk/ with calibration and frame grid"
    )
    parser.add_argument(
        "--tools", type=Path, default=Path(__file__).resolve().parents[1] / "rover"
    )
    parser.add_argument(
        "--index", type=Path, help="Cached JSON from the HF datasets tree/main API"
    )
    parser.add_argument(
        "--window",
        type=float,
        default=1.8,
        help="Window duration in seconds (default: 1.8)",
    )
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--index-only", action="store_true")
    return parser


def main():
    args = make_parser().parse_args()
    if not 0 < args.window <= 9:
        raise ValueError("Window must lie in (0, 9] seconds")
    cv2.setNumThreads(1)
    sys.path.insert(0, str(args.tools))
    import fetch_subset as helper

    cache = args.root / "rover-cache"
    cache.mkdir(exist_ok=True, parents=True)
    name = NAMES[args.dataset]
    source, groups = open_archive(name, args.index, helper, cache)
    print(name, {k: len(v) for k, v in groups.items()}, flush=True)
    if args.index_only:
        return
    prepare(args, helper, source, groups, cache)


class PartReader:
    """Reuse an unbound public CDN redirect, keeping per-worker HTTP connections."""

    def __init__(self):
        self.local = threading.local()
        self.urls = {}
        self.lock = threading.Lock()

    def __call__(self, url, start, end):
        if not 0 < end - start + 1 <= 24 << 20:
            raise ValueError(f"Oversize range: {start}-{end}")
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        session = self.local.session
        for attempt in range(5):
            try:
                with self.lock:
                    if url not in self.urls:
                        with session.get(
                            url,
                            params={"rover_subset": int(time.time())},
                            allow_redirects=False,
                            stream=True,
                            timeout=30,
                        ) as reply:
                            reply.raise_for_status()
                            self.urls[url] = reply.headers["Location"]
                    target = self.urls[url]
                with session.get(
                    target,
                    headers={"Range": f"bytes={start}-{end}"},
                    stream=True,
                    timeout=(15, 60),
                ) as reply:
                    if reply.status_code == 403:
                        with self.lock:
                            if self.urls.get(url) == target:
                                self.urls.pop(url)
                    if reply.status_code != 206 or not reply.headers.get(
                        "Content-Range", ""
                    ).startswith(f"bytes {start}-{end}/"):
                        raise OSError(
                            f"CDN returned invalid range, status {reply.status_code}"
                        )
                    data = reply.content
                    if len(data) != end - start + 1:
                        raise OSError("Truncated CDN range")
                    return data
            except (OSError, KeyError) as exc:
                if attempt == 4:
                    raise OSError(
                        f"Cannot read {url} bytes {start}-{end}, {type(exc).__name__}"
                    ) from None
                time.sleep(2**attempt)


def prepare(args, helper, source, groups, cache):
    name = args.dataset
    prepared = args.root / (name + "-lk")
    output = args.root / "inputs" / name
    output.mkdir(exist_ok=True, parents=True)
    raw = yaml.safe_load((args.tools / "calib/calib_t265.yaml").read_text())
    intr = yaml.safe_load((prepared / "intrinsics.yaml").read_text())
    target_k = projection(*(intr[k] for k in ("fx", "fy", "cx", "cy")))
    rect_from_imu = np.linalg.inv(np.asarray(intr["T_imu_rect"]))
    intr["T_camera_output"] = rect_from_imu.tolist()
    profile = output / "metadata" / f"{args.window:g}s"
    profile.mkdir(parents=True, exist_ok=True)
    for target in (output, profile):
        (target / "intrinsics.yaml").write_text(yaml.safe_dump(intr))

    times = timestamps(prepared / "mav0/cam0/data.csv")
    windows = list(schedule(times, 9.0, 0.0, args.window))
    selected = [int(times[i]) for start, end in windows for i in range(start, end + 1)]
    imu = next(
        e for e in groups["text"] if e["name"].endswith("realsense_T265/imu/imu.txt")
    )
    raw_imu_path = cache / f"{name}-imu.txt"
    if not raw_imu_path.exists():
        buf = source.read(imu["off"], member_end(imu))
        raw_imu_path.write_bytes(helper.decode_member(buf, 0, imu))
    gyro = np.loadtxt(raw_imu_path, delimiter=",", usecols=(0, 4, 5, 6))
    gyro = gyro[np.argsort(gyro[:, 0], kind="stable")]
    gyro = gyro[np.r_[True, np.diff(gyro[:, 0]) > 0]]
    first = max(0, gyro[:, 0].searchsorted(selected[0] * 1e-9) - 1)
    last = gyro[:, 0].searchsorted(selected[-1] * 1e-9) + 1
    gyro[:, 1:] = gyro[:, 1:] @ rect_from_imu[:3, :3].T
    if (
        not np.all(np.isfinite(gyro))
        or gyro[0, 0] > selected[0] * 1e-9
        or gyro[-1, 0] < selected[-1] * 1e-9
    ):
        raise ValueError("Gyroscope does not cover selected frames with finite samples")
    for target, rows in ((profile, gyro[first:last]), (output, gyro)):
        pending = target / "gyro.tmp.csv"
        np.savetxt(pending, rows, delimiter=",", fmt="%.9f", header="t,wx,wy,wz")
        pending.replace(target / "gyro.csv")

    maps = {}
    jobs = []
    matches = {}
    for idx, side in enumerate(("left", "right")):
        camera = raw[f"cam{idx}"]
        maps[side] = cv2.fisheye.initUndistortRectifyMap(
            projection(*camera["intrinsics"]),
            np.array(camera["distortion"]),
            np.array(intr[f"R_rect_cam{idx}"]),
            target_k,
            (intr["width"], intr["height"]),
            cv2.CV_16SC2,
        )
        (output / side).mkdir(exist_ok=True)
        members = {stamp(e): e for e in groups["cam_" + side]}
        stamps = np.array(sorted(members), dtype=np.int64)
        deltas = []
        for tick in selected:
            j = stamps.searchsorted(tick)
            closest = int(
                min(stamps[max(0, j - 1) : j + 1], key=lambda ns: abs(ns - tick))
            )
            delta = abs(closest - tick)
            if delta > (0 if side == "left" else 2_000_000):
                raise ValueError(f"No {side} image for {tick}: offset {delta} ns")
            deltas.append(delta)
            path = output / side / f"{tick}.png"
            if not path.exists():
                jobs.append((side, path, members[closest]))
        matches[side] = max(deltas)
    jobs.sort(key=lambda job: job[1].stem)
    print(
        f"{name}: {len(windows)} windows, {len(selected)} stereo times, "
        f"{len(jobs)} missing images, {sum(e['csize'] for _, _, e in jobs) / 1e6:.0f} MB; "
        f"max raw timestamp offsets (ns): {matches}",
        flush=True,
    )

    def decode(job):
        side, path, member = job
        buf = source.read(member["off"], member_end(member))
        png = helper.decode_member(buf, 0, member)
        frame = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        if frame is None or frame.shape != (800, 848):
            raise OSError(f"Invalid frame {member['name']}")
        rect = cv2.remap(frame, *maps[side], cv2.INTER_LINEAR)
        tmp = path.with_suffix(".tmp.png")
        if not cv2.imwrite(str(tmp), rect):
            raise OSError(f"Cannot encode {path}")
        tmp.replace(path)

    with ThreadPoolExecutor(args.jobs) as pool:
        for i, done in enumerate(
            as_completed([pool.submit(decode, job) for job in jobs]), 1
        ):
            done.result()
            if i % 100 == 0:
                print(f"{name}: wrote {i}/{len(jobs)}", flush=True)
    manifest = json.loads((prepared / "depth-manifest.json").read_text())
    reference = {r["image_timestamp_ns"]: r["image_sha256"] for r in manifest["frames"]}
    for side in maps:
        for tick in selected:
            path = output / side / f"{tick}.png"
            if (
                side == "left"
                and hashlib.sha256(path.read_bytes()).hexdigest() != reference[tick]
            ):
                raise OSError(
                    f"Encoded image differs from the original prepared image: {path}"
                )
            frame = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if frame is None or frame.shape != (480, 640) or frame.dtype != np.uint8:
                raise OSError(f"Bad prepared frame {side}/{tick}")
    summary = {
        "dataset": NAMES[name],
        "window_s": args.window,
        "period_s": 9.0,
        "phase_s": 0.0,
        "max_timestamp_offset_ns": matches,
        "stereo_pairs": len(selected),
        "matching_left_sha256": len(selected),
        "profile_gyro_rows": int(last - first),
        "windows_ns": [[int(times[a]), int(times[b])] for a, b in windows],
    }
    (profile / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"{name}: verified {len(selected)} stereo pairs and {last - first} window-spanning gyro rows",
        flush=True,
    )


if __name__ == "__main__":
    main()
