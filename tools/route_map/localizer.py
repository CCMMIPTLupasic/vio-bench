"""Portable map for blind re-localization. No access to reference trajectories during queries."""

import cv2
import numpy as np
from tools.route_map.features import match
from tools.route_map.mapper import frames_to_camera, histogram, word_ids
from tools.route_map.reconstruct import query
from tools.route_map.run import inputs


def export(name):
    K, T, tr, ts, idx, _, des = inputs(name)
    z = np.load(name + "_sift.npz")
    geom = np.load(name + "_map.npz")
    m = int(geom["m"])
    n = z["cuts"][m]
    _, centers = frames_to_camera(tr[idx[:m]], T)
    np.savez_compressed(
        name + "_portable.npz",
        K=K,
        T=T,
        pos=centers,
        xyz=geom["xyz"],
        sift=z["des"][:n],
        cuts=z["cuts"][: m + 1],
        orb=np.vstack(des[:m]),
        orb_cuts=np.cumsum([0] + list(map(len, des[:m]))),
        uv=z["rows"][:n, :2],
        times=ts[:m],
        ids=idx[:m],
    )


def root(d):
    return np.sqrt(d.astype("f") / np.maximum(d.sum(1, keepdims=True).astype("f"), 1))


class Localizer:
    def __init__(self, map_file):
        with np.load(map_file, allow_pickle=False) as data:
            self.K = data["K"]
            self.T = data["T"]
            self.C = data["pos"]
            self.ids = data["ids"]
            counts = data["cuts"][1:-1]
            self.points = np.split(data["xyz"], counts)
            self.valid = [np.isfinite(x).all(axis=1) for x in self.points]
            self.uv = np.split(data["uv"], counts)
            self.d = np.split(root(data["sift"]), counts)
            self.index = histogram(
                np.split(data["orb"], data["orb_cuts"][1:-1])
            ).T.tocsr()
            self.idf = np.log(
                (len(self.C) + 1) / (1 + np.diff(self.index.indptr))
            ).astype("f")
        self.orb = cv2.ORB_create(
            nfeatures=850, scaleFactor=1.2, nlevels=6, edgeThreshold=18, fastThreshold=9
        )
        self.sift = cv2.SIFT_create(nfeatures=1150, contrastThreshold=0.015)

    def locate(self, gray, seed=0):
        """Return None on insufficient geometry. One grayscale frame, no initial guess."""
        if gray.ndim != 2 or gray.dtype != np.uint8:
            raise ValueError("Expected uint8 grayscale")
        _, desc = self.orb.detectAndCompute(gray, None)
        if desc is None:
            return None
        words = np.unique(word_ids(desc))
        scores = np.asarray(self.index[words].T @ self.idf[words]).ravel()
        inds = np.argsort(-scores)[:6]
        keys, d = self.sift.detectAndCompute(gray, None)
        if d is None:
            return None
        d = root(d)
        u = np.float32([q.pt for q in keys])
        links = [(i, match(d, self.d[i])) for i in inds]
        cv2.setRNGSeed(int(seed))
        result = query(self.K, self.T, u, links, self.points, self.valid, self.C)
        if result is None:
            return None
        result["query_uv"] = u[result["pairs"][:, 0].astype(int)]
        return result


def row(j, i, t, answer):
    if answer is None:
        return np.r_[j, i, t, np.full(14, np.nan)]
    return np.r_[
        j,
        i,
        t,
        answer["body"],
        answer["n"],
        answer["ratio"],
        answer["spread"],
        answer["res"],
        answer["nref"],
        answer["ref"],
        answer["base"],
    ]
