"""Short-lived RGB-D anchors. Prefer the longest valid baseline in a bounded window."""

from collections import deque
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.night.bridge import (
    Config,
    P,
    camera_to_body,
    correct,
    frame,
    frames_to_camera,
    move,
)
from tools.route_map.night.park_full import score


class Anchor:
    def __init__(self, img, x, K, T, window):
        self.K = K
        self.T = T
        r, p = frames_to_camera(x[None], T)
        self.recent = deque([(img, r[0], p[0])], maxlen=window)

    def step(self, cur, t):
        for j, (prev, r, p) in enumerate(self.recent):
            value = move(prev, cur, self.K)
            if value is not None:
                break
        else:
            raise RuntimeError("No valid relative pose")
        R, x, support, *_ = value
        p = p + r @ x
        r = r @ R
        self.recent.append((cur, r, p))
        return np.r_[t, camera_to_body(r, p, self.T)], support, j


def study(windows):
    full = np.load(P / "full_3_0.npz")["raw"]
    z = np.load("park_cam.npz")
    q = np.load("tail.npz")["out"]
    with ZipFile("park_images.zip") as old, ZipFile("tail_images.zip") as extra:
        ref = frame(3896, old, extra)
        frames = [frame(i, old, extra) for i in range(3900, 4380)]
    for w in windows:
        state = Anchor(ref, full[3896], z["K"], z["T"], w)
        start = perf_counter()
        poses = []
        fallback = 0
        for i, img in enumerate(frames):
            cv2.setRNGSeed(3900 + i)
            try:
                y, s, j = state.step(img, full[3900 + i, 0])
            except RuntimeError:
                break
            poses.append(y)
            fallback += int(j != 0)
        if len(poses) != 480:
            print(w, "incomplete", len(poses), flush=True)
            continue
        elapsed = perf_counter() - start
        poses = np.array(poses)
        a = np.vstack([full[:3900], poses])
        errs = [score(a)[0]["tail"]["fixed"]]
        for rel in (False, True):
            b, d = correct(poses, q, config=Config(gain=0.2, relative_gate=rel))
            e = score(np.vstack([full[:3900], b]))[0]["tail"]
            errs.extend([e["fixed"], e["fixed_last"], d[-1, 0]])
        np.savez_compressed(
            P / f"anchor_{w}.npz",
            poses=poses,
            results=errs,
            fallback=fallback,
            seconds=elapsed,
        )
        print(w, fallback, round(elapsed, 2), np.round(errs, 3), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    study([1, 2, 3, 4, 5, 8, 10])
