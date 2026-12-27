"""Coarse 3D neighborhood voting from RootSIFT, then geometric verification.

This independent search does not read local odometry or any previous query.
Use a single worker per instance. Both index and descriptors reside on CPU.
"""

from time import perf_counter

import cv2
import numpy as np
from tools.route_map.features import match
from tools.route_map.fusion import qualified
from tools.route_map.localizer import Localizer, root, row
from tools.route_map.reconstruct import query


class Neighborhood(Localizer):
    def __init__(self, map_file, spatial=True):
        self.spatial = spatial
        super().__init__(map_file)
        self.bank = np.vstack(self.d)
        self.labels = np.repeat(np.arange(len(self.d)), list(map(len, self.d)))
        cv2.setRNGSeed(461)
        self.tree = cv2.flann_Index(self.bank, dict(algorithm=1, trees=3))
        dist = np.linalg.norm(self.C[:, None] - self.C[None, :], axis=2)
        self.near = np.exp(-0.5 * (dist / 1.2) ** 2)

    def locate(self, gray, seed=0):
        keys, d = self.sift.detectAndCompute(gray, None)
        if d is None:
            return None
        u = np.float32([q.pt for q in keys])
        d = root(d)
        idx, dist = self.tree.knnSearch(d, 2, params=dict(checks=48))
        weights = (
            np.maximum(0.0, 1.0 - dist[:, 0] / np.maximum(1.0e-6, dist[:, 1])) ** 2
        )
        scores = np.bincount(self.labels[idx[:, 0]], weights, minlength=len(self.C))
        votes = (
            scores + 0.35 * np.einsum("ij,j->i", self.near, scores)
            if self.spatial
            else scores
        )
        inds = np.argsort(-votes)[:6]
        links = [(i, match(d, self.d[i])) for i in inds]
        cv2.setRNGSeed(int(seed))
        value = query(self.K, self.T, u, links, self.points, self.valid, self.C)
        if value is not None:
            value["query_uv"] = u[value["pairs"][:, 0].astype(int)]
        return value


def quick(n, step):
    from zipfile import ZipFile

    from tools.route_map.night.protocol import perturb

    start = perf_counter()
    model = Neighborhood(n + "_portable.npz")
    print(n, perf_counter() - start, model.bank.shape, flush=True)
    with ZipFile(n + "_images.zip") as f:
        rows = np.load(n + "_replay.npz")["out"]
        for c in ("original", "occluded", "blur", "exposure"):
            y = []
            dt = []
            for j, i, t in rows[::step, :3]:
                gray = cv2.imdecode(np.frombuffer(f.read(str(int(i)) + ".jpg"), "B"), 0)
                gray = perturb(gray, c, int(i))
                a = perf_counter()
                y.append(row(j, i, t, model.locate(gray, int(j) + 1000)))
                dt.append(perf_counter() - a)
            print(
                n,
                c,
                len(y),
                sum(map(qualified, y)),
                np.percentile(dt, [50, 95]),
                flush=True,
            )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for n in ("park", "garden"):
        quick(n, 10)
