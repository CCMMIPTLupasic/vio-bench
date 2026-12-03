"""Range-download only the requested OVC frames and metadata of a public M3ED sequence."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import os
from pathlib import Path
import threading
import time
import h5py
import numpy as np
import requests


def read_range(session, url, lo, size):
    for attempt in range(5):
        try:
            r = session.get(
                url, headers={"Range": f"bytes={lo}-{lo + size - 1}"}, timeout=60
            )
            if (
                r.status_code != 206
                or not r.headers.get("Content-Range", "").startswith(
                    f"bytes {lo}-{lo + size - 1}/"
                )
                or len(r.content) != size
            ):
                raise IOError(f"Unexpected range response, HTTP {r.status_code}")
            return r.content
        except (OSError, requests.RequestException):
            if attempt == 4:
                raise
            time.sleep(attempt + 1)


class HttpFile(io.RawIOBase):
    def __init__(self, url, cache):
        self.url = url
        self.session = requests.Session()
        r = self.session.head(url, timeout=30)
        r.raise_for_status()
        self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)

    def seek(self, offset, whence=0):
        self.pos = (
            0 if whence == 0 else self.pos if whence == 1 else self.size
        ) + offset
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, buffer):
        end = min(self.pos + len(buffer), self.size)
        written = 0
        while self.pos < end:
            lo = self.pos // 65536 * 65536
            count = min(self.size - lo, max(65536, ((end - lo) // 65536) * 65536))
            path = self.cache / f"{lo}-{count}"
            if path.exists():
                chunk = path.read_bytes()
            else:
                chunk = read_range(self.session, self.url, lo, count)
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_bytes(chunk)
                tmp.replace(path)
            n = min(end - self.pos, lo + count - self.pos)
            buffer[written : written + n] = chunk[self.pos - lo : self.pos - lo + n]
            written += n
            self.pos += n
        return written


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequence")
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--layout", choices=("graph", "intermediate", "validation"), default="graph"
    )
    ap.add_argument("--bursts", type=int, default=16)
    a = ap.parse_args()
    if not a.sequence.replace("_", "").isalnum() or a.bursts < 1:
        raise ValueError("Invalid sequence or burst count")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"https://m3ed-dist.s3.us-west-2.amazonaws.com/processed/{a.sequence}/{a.sequence}"
    resource = HttpFile(prefix + "_data.h5", a.out.parent / (a.sequence + "-metadata"))
    if not (a.out.parent / (a.sequence + "-pose_gt.h5")).exists():
        resp = requests.get(prefix + "_pose_gt.h5", timeout=60)
        resp.raise_for_status()
        (a.out.parent / (a.sequence + "-pose_gt.h5")).write_bytes(resp.content)
    local = threading.local()

    def fetch(job):
        side, i, off, size, mask = job
        if not hasattr(local, "session"):
            local.session = requests.Session()
        return side, i, read_range(local.session, resource.url, off, size), mask

    with h5py.File(resource, "r") as f, h5py.File(a.out, "a") as out:
        if (
            out.attrs.get("sequence", a.sequence) != a.sequence
            or out.attrs.get("layout", a.layout) != a.layout
        ):
            raise ValueError("Mirror mismatch")
        out.attrs["sequence"] = a.sequence
        out.attrs["layout"] = a.layout
        for name in ["ovc/ts", "ovc/imu/ts", "ovc/imu/omega"]:
            if name not in out:
                out[name] = f[name][:]
        for name in ["ovc/left/calib", "ovc/right/calib", "ovc/imu/calib"]:
            for key, ds in f[name].items():
                if isinstance(ds, h5py.Dataset) and name + "/" + key not in out:
                    out[name + "/" + key] = ds[()]
        total = len(out["ovc/ts"])
        if "have" not in out:
            out["have"] = np.zeros((2, total), np.uint8)
        if a.layout == "validation":
            # Uniformly spaced intervals fixed from sequence length, before using GT.
            starts = (
                np.unique(
                    np.rint(np.linspace(0, (total - 46) // 45, a.bursts)).astype(int)
                )
                * 45
            )
            if "starts" not in out:
                out["starts"] = starts
            if not np.array_equal(out["starts"][:], starts):
                raise ValueError("Different burst schedule")
            ids = sorted(
                {int(i) for start in starts for i in range(start, start + 46, 3)}
            )
        elif a.layout == "intermediate":
            ids = [i for i in range(total) if i % 3]
        else:
            ids = list(range(0, total, 3))
        sides = ["left"] if a.layout == "intermediate" else ["left", "right"]
        jobs = []
        for side, name in enumerate(sides):
            key = "ovc/" + name + "/data"
            ds = f[key]
            if key not in out:
                out.create_dataset_like(key, ds)
            for i in ids:
                if out["have"][side, i]:
                    continue
                meta = ds.id.get_chunk_info_by_coord((i, 0, 0, 0))
                jobs.append((side, i, meta.byte_offset, meta.size, meta.filter_mask))
        print(
            "sequence",
            a.sequence,
            "frames",
            total,
            "requested chunks",
            len(jobs),
            "MB",
            sum(j[3] for j in jobs) // 10**6,
            flush=True,
        )
        with ThreadPoolExecutor(12) as pool:
            for k in range(0, len(jobs), 48):
                for side, i, blob, mask in pool.map(fetch, jobs[k : k + 48]):
                    out["ovc/" + sides[side] + "/data"].id.write_direct_chunk(
                        (i, 0, 0, 0), blob, filter_mask=mask
                    )
                    out["have"][side, i] = 1
                out.flush()
                print("chunks", min(k + 48, len(jobs)), flush=True)


if __name__ == "__main__":
    main()
