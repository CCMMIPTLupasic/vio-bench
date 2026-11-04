"""FieldSAFE (Kragh et al. 2017: tractor mowing a grass field, Denmark) as an E0 source, streamed from the ROS bags
over HTTP (landmarks/rosbag_http.py): nothing but the kept topics is stored.

  src = FieldSafe("2016-10-25-11-09-42", t_max=None, streams=6)
  src.load(cells)          # one pass: left gray frames, stereo depth -> per-cell stats, VN-100 IMU, RTK GGA
Kept topics: /Multisense/left/image_rect_color (bgr8 1024x544 ~6.5 Hz, rectified, P: fx 580.64, cx 512, cy 254.5),
/Multisense/depth (32FC1 m, left optical frame; evaluation only), /VectorNav_IMU/imu (50 Hz, frame imu_link,
camera extrinsics unknown -> estimated from flow), /fmData/gps_rx (raw NMEA; GGA fix 4 = RTK fixed).
"""
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from landmarks.rosbag_http import BagIndex, stream_messages

BASE = "https://share.theailab.dk/share/FieldSAFE/"
T_IMG, T_DEPTH, T_IMU, T_GPS = ("/Multisense/left/image_rect_color", "/Multisense/depth", "/VectorNav_IMU/imu", "/fmData/gps_rx")
SIZE = (1024, 544)
P = dict(fx=580.6427001953125, fy=580.6427001953125, cx=512.0, cy=254.5)   # left image_rect_color camera_info P


def _str(b, o):
    n = struct.unpack_from("<I", b, o)[0]
    return b[o + 4:o + 4 + n], o + 4 + n


def _header(b):
    _, s, ns = struct.unpack_from("<III", b, 0)
    _, o = _str(b, 12)
    return s + ns * 1e-9, o


def decode_image(b):
    t, o = _header(b)
    h, w = struct.unpack_from("<II", b, o); o += 8
    enc, o = _str(b, o); o += 1
    step, n = struct.unpack_from("<II", b, o); o += 8
    dt = np.float32 if enc == b"32FC1" else np.uint8
    a = np.frombuffer(b, dt, count=n // np.dtype(dt).itemsize, offset=o)
    return t, enc, a.reshape(h, -1) if enc == b"32FC1" else a.reshape(h, step)[:, :w * 3].reshape(h, w, 3)


def decode_imu(b):
    t, o = _header(b)
    v = struct.unpack_from("<4d9d3d9d3d", b, o)
    return t, v[13:16], v[25:28], v[:4]


def gga(line):
    """$..GGA -> (lat deg, lon deg, alt m, fix quality) or None."""
    f = line.split(",")
    if len(f) < 10 or not f[2] or not f[4]:
        return None
    lat = float(f[2][:2]) + float(f[2][2:]) / 60; lon = float(f[4][:3]) + float(f[4][3:]) / 60
    lat = -lat if f[3] == "S" else lat; lon = -lon if f[5] == "W" else lon
    return lat, lon, float(f[9] or "nan"), int(f[6] or 0)


class FieldSafe:
    def __init__(self, bag, t_max=None, streams=6, scale=1.0):
        self.url = BASE + bag + ".bag"
        self.idx = BagIndex(self.url)
        self.t_max, self.streams, self.scale = t_max, streams, scale
        self.t0 = self.idx.chunks[0]["t0"]

    def _ranges(self):
        ch = [c for c in self.idx.chunks if self.t_max is None or c["t0"] <= self.t0 + self.t_max]
        pos = [c["pos"] for c in ch]
        end = self.idx.chunks[len(ch)]["pos"] if len(ch) < len(self.idx.chunks) else self.idx.index_pos
        cut = np.linspace(0, len(pos), self.streams + 1).astype(int)
        return [(pos[a], pos[b] if b < len(pos) else end) for a, b in zip(cut[:-1], cut[1:]) if b > a]

    def load(self, cells, log=print):
        """-> dict(t, imgs, depth=(td, dmed, dval), imu=(t, w, a, q), gps=(t, enu, fix), nmea=Counter, bytes, seconds)."""
        conns = {c: v["topic"] for c, v in self.idx.conns.items()}
        topics = {T_IMG, T_DEPTH, T_IMU, T_GPS}
        lock = threading.Lock(); nbytes = [0]; T0 = time.time()
        def prog(n):
            if isinstance(n, str):
                log("  [fieldsafe] " + n); return
            with lock:
                nbytes[0] += 1 << 30
                log(f"  [fieldsafe] {nbytes[0] / 1e9:.0f} GB, {nbytes[0] / 1e6 / (time.time() - T0):.0f} MB/s")
        def part(rng):
            out = dict(img=[], dep=[], imu=[], gps=[], hdt=[], nmea={})
            for tp, _, d in stream_messages(self.url, topics, rng[0], rng[1], conns=conns, log=prog):
                if tp == T_IMG:
                    t, _, im = decode_image(d)
                    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                    if self.scale != 1.0:
                        g = cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
                    out["img"].append((t, g))
                elif tp == T_DEPTH:
                    t, _, z = decode_image(d)
                    if self.scale != 1.0:
                        z = cv2.resize(z, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_NEAREST)
                    ok = np.isfinite(z) & (z > 0.3)
                    med, cnt = cells.median(np.where(ok, z, np.nan), ok)
                    out["dep"].append((t, med, cnt / np.maximum(cells.npix, 1)))
                elif tp == T_IMU:
                    out["imu"].append(decode_imu(d))
                else:
                    t, o = _header(d); s, _ = _str(d, o)
                    for line in s.decode(errors="replace").split("\n"):
                        line = line.strip()
                        if not line.startswith("$"):
                            continue
                        k = line[3:6]; out["nmea"][k] = out["nmea"].get(k, 0) + 1
                        if k == "GGA":
                            g = gga(line)
                            if g:
                                out["gps"].append((t, *g))
                        elif k == "HDT":     # dual-antenna RTK heading, deg (true north): heading GT for E2
                            f = line.split(",")
                            if len(f) > 1 and f[1]:
                                out["hdt"].append((t, float(f[1])))
            return out
        rngs = self._ranges()
        log(f"  [fieldsafe] {len(rngs)} streams, {(rngs[-1][1] - rngs[0][0]) / 1e9:.1f} GB")
        with ThreadPoolExecutor(len(rngs)) as ex:
            parts = list(ex.map(part, rngs))
        cat = lambda k: sorted([x for p in parts for x in p[k]], key=lambda x: x[0])
        img, dep, imu, gps, hdt = cat("img"), cat("dep"), cat("imu"), cat("gps"), cat("hdt")
        nmea = {}
        for p in parts:
            for k, v in p["nmea"].items():
                nmea[k] = nmea.get(k, 0) + v
        g = np.array(gps); lat0, lon0 = g[0, 1], g[0, 2]
        R = 6378137.0
        enu = np.stack([np.radians(g[:, 2] - lon0) * R * np.cos(np.radians(lat0)), np.radians(g[:, 1] - lat0) * R, g[:, 3] - g[0, 3]], 1)
        return dict(t=np.array([x[0] for x in img]), imgs=[x[1] for x in img],
                    depth=(np.array([x[0] for x in dep]), np.array([x[1] for x in dep], np.float32), np.array([x[2] for x in dep], np.float32)),
                    imu=(np.array([x[0] for x in imu]), np.array([x[1] for x in imu]), np.array([x[2] for x in imu]), np.array([x[3] for x in imu])),
                    gps=(g[:, 0], enu, g[:, 4].astype(int)), hdt=np.array(hdt).reshape(-1, 2), nmea=nmea, bytes=rngs[-1][1] - rngs[0][0], seconds=time.time() - T0)
