"""Track projected map features between independent localization attempts, no query depth."""

import zipfile
from time import perf_counter

import cv2
import numpy as np
from tools.route_map.fusion import qualified
from tools.route_map.localizer import Localizer
from tools.route_map.mapper import camera_to_body, pose_estimate


def follow(prev, cur, uv):
    uv = uv.astype("f")
    kw = dict(winSize=(17, 17), maxLevel=3, minEigThreshold=1.0e-4)
    dst, s, _ = cv2.calcOpticalFlowPyrLK(prev, cur, uv, None, **kw)
    back, t, _ = cv2.calcOpticalFlowPyrLK(cur, prev, dst, None, **kw)
    good = (s[:, 0] > 0) & (t[:, 0] > 0) & (np.linalg.norm(back - uv, axis=1) < 0.7)
    return dst, good & np.all(
        (dst >= 8) & (dst < np.asarray(cur.shape[::-1]) - 8), axis=1
    )


class Tracking:
    def __init__(self, model, diagnostic=None):
        self.diagnostic = diagnostic
        self.model = model
        self.last = None
        self.pts = np.empty((0, 3))
        self.uv = np.empty((0, 2))
        self.frames = np.empty(0)

    def step(self, gray, measurement=None):
        self.report = np.full(12, np.nan)
        if len(self.pts):
            uv, ok = follow(self.last, gray, self.uv)
            self.pts, self.uv, self.frames = self.pts[ok], uv[ok], self.frames[ok]
        self.last = gray
        if measurement is not None:
            refs = measurement[:, 4].astype(int)
            xyz = np.array(
                [self.model.points[r][int(b)] for r, b in zip(refs, measurement[:, 1])]
            )
            self.pts = np.vstack([xyz, self.pts])
            self.frames = np.r_[refs, self.frames]
            self.uv = np.vstack([measurement[:, -2:], self.uv])
        if len(self.pts) < 8:
            return None
        _, take = np.unique(np.floor(self.uv / 4), axis=0, return_index=True)
        self.pts, self.uv, self.frames = (
            self.pts[take],
            self.uv[take],
            self.frames[take],
        )
        sol = pose_estimate(self.pts, self.uv, self.model.K)
        if sol is None:
            return None
        R, c, keep, err = sol
        self.pts, self.uv, self.frames = (
            self.pts[keep],
            self.uv[keep],
            self.frames[keep],
        )
        spread = np.sqrt(np.maximum(0, np.linalg.eigvalsh(np.cov(self.uv.T))[0]))
        if self.diagnostic is not None:
            self.report = np.r_[
                camera_to_body(R, c, self.model.T),
                len(keep),
                len(set(self.frames)),
                spread,
                np.asarray(self.diagnostic(self.pts, R, c, self.model.K, err)),
            ]
        if len(keep) < 12 or spread < 25 or len(set(self.frames)) < 2:
            return None
        return camera_to_body(R, c, self.model.T)


def test():
    cv2.setNumThreads(1)
    model = Localizer("park_portable.npz")
    archive = zipfile.ZipFile("park_images.zip")
    extra = zipfile.ZipFile("tail_images.zip")
    z = np.load("tail.npz")
    cases = {i: Tracking(model) for i in [1, 3, 5, 8, 10]}
    outputs = {i: [] for i in cases}
    for k, row in enumerate(z["out"]):
        i = int(row[1])
        file = str(i) + ".jpg"
        img = cv2.imdecode(
            np.frombuffer(
                (archive if file in archive.namelist() else extra).read(file), "B"
            ),
            0,
        )
        obs = z[str(i)] if qualified(row) else None
        for stride, tracker in cases.items():
            cv2.setRNGSeed(i)
            start = perf_counter()
            body = tracker.step(img, obs if k % stride == 0 else None)
            outputs[stride].append(
                np.r_[
                    row[2],
                    body if body is not None else np.full(7, np.nan),
                    len(tracker.pts),
                    perf_counter() - start,
                ]
            )
    np.savez("trk.npz", **{str(k): a for k, a in outputs.items()})


if __name__ == "__main__":
    test()
