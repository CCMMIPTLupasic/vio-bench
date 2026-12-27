"""Incremental tall-crop test. Retain up to 41 recent clouds and one camera pose."""

import json
import sys
import time
from collections import deque
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from tools.route_map.night.fields import point_cloud, spectrum, unit
from tools.route_map.night.row_test import curves, reliable, report
from tools.route_map.night.terra import K, P


class TallRows:
    def __init__(self, K, window=5.0):
        self.K = K
        self.window = window
        self.buffer = deque(maxlen=41)
        self.initial = []
        self.axis = None
        self.current = np.zeros(3)
        self.target = np.zeros(3)
        self.last = self.last_out = self.last_obs = None
        self.s = 0.0
        self.updates = 0

    def measure(self, x, d, r):
        p = x[1:4]
        if self.buffer:
            self.s += np.linalg.norm(p - self.buffer[-1][1])
        self.buffer.append((self.s, p.copy(), r.apply(point_cloud(d, self.K)) + p))
        while self.buffer[0][0] < self.s - self.window:
            self.buffer.popleft()
        a = self.buffer[0]
        along = unit(p - a[1])
        down = r.apply([0.0, 1.0, 0.0])
        dist = self.s - a[0]
        straight = np.linalg.norm(p - a[1]) / max(0.001, dist)
        if (
            dist >= min(self.window * 0.6, 2.0)
            and straight > 0.975
            and r.apply([0.0, 0.0, 1.0]) @ along >= 0.75
        ):
            z = spectrum(np.vstack([v[2] for v in self.buffer]), p, along, down)
            f = reliable(np.r_[self.s, straight, along, z][None])[0]
            if f[6] > 0.17:
                u = unit(
                    np.cos(z[0]) * along + np.sin(z[0]) * unit(np.cross(down, along))
                )
                if self.axis is None:
                    self.initial.append(u)
                    if len(self.initial) >= 8:
                        self.axis = unit(np.median(self.initial, axis=0))
                if self.axis is not None:
                    if u @ self.axis < 0:
                        u = -u
                    e = np.cross(u, self.axis)
                    rv = unit(e) * np.arcsin(min(1.0, np.linalg.norm(e)))
                    if np.linalg.norm(rv - self.current) < np.deg2rad(22):
                        self.target += 0.2 * (rv - self.target)
                        self.updates += 1
        if self.last_obs is not None:
            v = self.target - self.current
            self.current += v * min(
                1.0,
                np.deg2rad(2)
                * (x[0] - self.last_obs)
                / max(np.linalg.norm(v), 1.0e-10),
            )
        self.last_obs = x[0]

    def step(self, x, d=None):
        x = np.array(x, float, copy=True)
        if (
            x.shape != (8,)
            or not np.isfinite(x).all()
            or self.last is not None
            and x[0] <= self.last[0]
        ):
            raise ValueError("Bad pose or time")
        r = Rotation.from_quat(x[4:])
        out = x.copy()
        if self.last is not None and self.updates:
            out[1:4] = self.last_out + Rotation.from_rotvec(self.current).apply(
                x[1:4] - self.last[1:4]
            )
        if d is not None:
            self.measure(x, d, r)
        if self.updates:
            out[4:] = (Rotation.from_rotvec(self.current) * r).as_quat()
        self.last = x
        self.last_out = out[1:4].copy()
        return out


def run(name, pace):
    tracks, g = curves()
    tr = tracks[name]
    out = tr.copy()
    state = TallRows(K)
    timers = []
    with ZipFile(P / "four_rows.zip") as f:
        start = time.monotonic()
        for i, x in enumerate(tr):
            due = start + (x[0] - tr[0, 0])
            if pace:
                time.sleep(max(0, due - time.monotonic()))
            t = time.monotonic()
            d = None
            if i % 4 == 0:
                d = cv2.imdecode(np.frombuffer(f.read(str(i) + ".png"), "B"), -1)
            out[i] = state.step(x, d)
            timers.append(
                [
                    time.monotonic() - t,
                    state.updates,
                    len(state.buffer),
                    sum(v[2].nbytes for v in state.buffer),
                ]
            )
    expected = np.load(P / f"row_{name}_cloud.npz")
    err = np.max(abs(out - expected["tr"]))
    q = np.array(timers)
    assert err < 1.0e-6, err
    stats = dict(
        **report(out, g),
        elapsed=time.monotonic() - start,
        updates=state.updates,
        capacity=int(q[:, 2].max()),
        peak_cloud=int(q[:, 3].max()),
        deviation=err,
        ms=np.percentile(q[::4, 0] * 1.0e3, [50, 95, 100]).tolist(),
    )
    print(
        name, stats["xy"], stats["updates"], stats["ms"], stats["deviation"], flush=True
    )
    if pace:
        np.savez_compressed(P / f"corn_stream_{name}.npz", out=out, timers=q)
        (P / f"corn_stream_{name}.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if sys.argv[1] == "dry":
        run("disparity", False)
    else:
        for name in ["disparity", "tracked", "linear"]:
            if time.time() + 370 > int(sys.argv[1]):
                break
            if not (P / f"corn_stream_{name}.json").exists():
                run(name, True)
