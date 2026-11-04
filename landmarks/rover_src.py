"""ROVER inputs for the far-landmarks experiments, straight from the HuggingFace ZIP mirror via HTTP Range
(tools/rover/fetch_subset.py), without writing the sequence to disk: only the selected frames are fetched.

  src = RoverZip(seq)
  t, imgs = src.frames("realsense_D435i/rgb", rate_hz=10, scale=1.0)   # timestamps [s], list of uint8 gray images
  t, gyro = src.vn100()                                                   # VN-100 gyro in body frame B [rad/s]
  t, xyz = src.gt()                                                       # prism positions (no orientation)
A local ASL copy (data/rover/<seq>/asl, aux/vn100_imu.txt, gt_tum.txt) can stand in for development: LocalRover.
"""
import io
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "rover"))
import fetch_subset as fs  # noqa: E402


def pick_rate(ts, rate_hz):
    """indices of ts (sorted, s) closest to a regular grid at rate_hz."""
    grid = np.arange(ts[0], ts[-1], 1.0 / rate_hz)
    idx = np.unique(np.clip(np.searchsorted(ts, grid), 0, len(ts) - 1))
    return idx


def stamp(name):
    """frame time from the file name: <t>.png (2024), <t>_raw.png (2023 depth), left_img_<n>_<t>.png (2023 T265)."""
    return float(re.search(r"(\d+\.\d+)(?:_raw)?\.png$", name).group(1))


def to_gray(data, scale):
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if scale != 1.0:
        im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return im


class HttpSource:
    """fetch_subset.Source over requests with keep-alive sessions (one per thread) and the HF -> CDN redirect resolved
    once per part (re-resolved every 20 min or on an error): per-frame Range requests then cost one round trip."""
    def __init__(self, parts):
        import requests
        self.requests = requests
        self.parts = parts
        self.size = sum(s for _, s in parts)
        self.tl = threading.local()
        self.cdn = {}
        self.lock = threading.Lock()

    def _session(self):
        if not hasattr(self.tl, "s"):
            self.tl.s = self.requests.Session()
        return self.tl.s

    def _url(self, url, fresh=False):
        with self.lock:
            u, ts = self.cdn.get(url, (None, 0))
        if fresh or u is None or time.time() - ts > 1200:
            r = self._session().get(url, headers={"Range": "bytes=0-0"}, allow_redirects=False, timeout=60)
            u = r.headers.get("Location", url) if r.status_code in (301, 302, 303, 307, 308) else url
            with self.lock:
                self.cdn[url] = (u, time.time())
        return u

    def _get(self, url, a, b, tries=6):
        for k in range(tries):
            try:
                r = self._session().get(self._url(url, fresh=k > 0), headers={"Range": f"bytes={a}-{b}"}, timeout=120)
                if r.status_code in (200, 206) and len(r.content) > 0:
                    return r.content if r.status_code == 206 else r.content[a:b + 1]
            except Exception as e:  # noqa: BLE001 - network hiccup: retry
                err = e
            time.sleep(1.5 * (k + 1))
        raise RuntimeError(f"range {a}-{b} of {url} failed")

    def read(self, start, end):  # inclusive
        out = []; base = 0
        for url, sz in self.parts:
            a, b = max(start, base), min(end, base + sz - 1)
            if a <= b:
                out.append(self._get(url, a - base, b - base))
            base += sz
        return b"".join(out)


class RoverZip:
    def __init__(self, seq, source="hf"):
        self.seq = seq
        self.src = HttpSource(fs.make_source(seq, source).parts)
        _, self.ents = fs.read_central_directory(self.src)

    def _member(self, suffix):
        e = [e for e in self.ents if e["name"].endswith(suffix)]
        assert len(e) == 1, (suffix, len(e))
        return self._read(e[0])

    def _read(self, e):
        # local header (30 B + name + extra) precedes the data; extra length is unknown before reading -> slack
        start = e["off"]
        buf = self.src.read(start, min(start + 30 + len(e["name"].encode()) + fs.SLACK + e["csize"] - 1, self.src.size - 1))
        return fs.decode_member(buf, 0, e)

    def frames(self, folder, rate_hz=10.0, scale=1.0, t_max=None, jobs=32, log_every=500):
        ents = [e for e in self.ents if f"/{folder}/" in "/" + e["name"] and e["name"].endswith(".png")]
        ts = np.array([stamp(e["name"]) for e in ents])
        o = np.argsort(ts); ents = [ents[i] for i in o]; ts = ts[o]
        if t_max is not None:
            keep = ts <= ts[0] + t_max; ents = [e for e, k in zip(ents, keep) if k]; ts = ts[keep]
        idx = pick_rate(ts, rate_hz)
        sel = [ents[i] for i in idx]
        t0 = time.time(); nbytes = [0]
        def get(e):
            d = self._read(e); nbytes[0] += len(d)
            return to_gray(d, scale) if not folder.endswith("depth") else cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_UNCHANGED)
        out = []
        with ThreadPoolExecutor(jobs) as ex:
            for k, im in enumerate(ex.map(get, sel)):
                out.append(im)
                if (k + 1) % log_every == 0:
                    dt = time.time() - t0
                    print(f"  [{folder}] {k + 1}/{len(sel)} frames, {nbytes[0] / 1e6:.0f} MB, {nbytes[0] / 1e6 / dt:.1f} MB/s", flush=True)
        return ts[idx], out

    def vn100(self):
        d = np.loadtxt(io.BytesIO(self._member("vn100/imu.txt")))
        return d[:, 1], d[:, 5:8]   # same columns as eval/orientation_rover.py: t, gyro (B)

    def gt(self):
        d = np.loadtxt(io.BytesIO(self._member("groundtruth.txt")))
        return d[:, 0], d[:, 1:4]


class LocalRover:
    """Development stand-in: T265 cam0 from a local ASL conversion."""
    def __init__(self, seqdir):
        self.d = seqdir

    def frames(self, folder, rate_hz=10.0, scale=1.0, t_max=None, **_):
        assert folder.endswith("cam_left"), "local copy has T265 cam0 only"
        a = np.loadtxt(f"{self.d}/asl/mav0/cam0/data.csv", delimiter=",", dtype=str, comments="#")
        ts = a[:, 0].astype(np.int64) * 1e-9
        if t_max is not None:
            a = a[ts <= ts[0] + t_max]; ts = ts[ts <= ts[0] + t_max]
        idx = pick_rate(ts, rate_hz)
        ims = [to_gray(open(f"{self.d}/asl/mav0/cam0/data/{a[i, 1]}", "rb").read(), scale) for i in idx]
        return ts[idx], ims

    def vn100(self):
        d = np.loadtxt(f"{self.d}/aux/vn100_imu.txt")
        return d[:, 1], d[:, 5:8]

    def gt(self):
        d = np.loadtxt(f"{self.d}/gt_tum.txt")
        return d[:, 0], d[:, 1:4]
