"""Grow a bounded landmark map, without knowing route duration or stopping the camera.

One caller per instance. Finalized blocks are eligible only after both time
and travelled distance since the *last* member exceed the exclusion limits.
All ray triangulations use past keyframes and uncorrected metric poses only.
"""

from collections import deque
from dataclasses import dataclass
from time import monotonic

import cv2
import numpy as np
from tools.route_map.build import encode
from tools.route_map.features import match
from tools.route_map.localizer import root
from tools.route_map.mapper import frames_to_camera, histogram, word_ids
from tools.route_map.reconstruct import landmark_map, multiview, query


@dataclass
class Entry:
    time: float
    distance: float
    rotation: np.ndarray
    center: np.ndarray
    orb: np.ndarray
    uv: np.ndarray
    desc: np.ndarray
    points: np.ndarray
    valid: np.ndarray


class Block:
    def __init__(self, items):
        self.items = list(items)
        self.index = histogram([v.orb for v in items]).T.tocsr()
        self.idf = np.log((len(items) + 1) / (1 + np.diff(self.index.indptr))).astype(
            "f"
        )

    def vote(self, words):
        return np.asarray(self.index[words].T @ self.idf[words]).ravel()


class Growing:
    def __init__(self, K, T, kind="mix", block=32, keep=12):
        if kind not in ("mix", "stereo", "tri"):
            raise ValueError(kind)
        self.K = K
        self.T = T
        self.kind = kind
        self.block = block
        self.previous = deque(maxlen=6)
        self.buffer = []
        self.chunks = deque(maxlen=keep)
        self.stats = []
        self.latest = None

    def locate(self, gray, seed, pose, depth, distance, store=True):
        start = monotonic()
        if self.latest is not None and (
            pose[0] <= self.latest[0] or distance < self.latest[1]
        ):
            raise ValueError("Non-monotone stream")
        self.latest = (pose[0], distance)
        o, u, d = encode(gray, depth.astype("f") / 4000, step=3)
        if not len(u) or not len(o):
            self.stats.append([pose[0], distance, 0, 0, 0, 0, 0, 0, 0])
            return None
        d = root(d)
        R, x = frames_to_camera(pose[None], self.T)
        R, x = R[0], x[0]
        before = monotonic()
        usable = [
            b
            for b in self.chunks
            if pose[0] - b.items[-1].time >= 15
            and distance - b.items[-1].distance >= 5.0
        ]
        answer = None
        if usable:
            w = np.unique(word_ids(o))
            votes = np.concatenate([b.vote(w) for b in usable])
            items = [a for b in usable for a in b.items]
            order = np.argsort(-votes)[:6]
            links = [(i, match(d, items[i].desc)) for i in order]
            cv2.setRNGSeed(int(seed))
            answer = query(
                self.K,
                self.T,
                u,
                links,
                [v.points for v in items],
                [v.valid for v in items],
                np.stack([v.center for v in items]),
            )
        searched = monotonic()
        if not store:
            self.stats.append(
                [
                    pose[0],
                    distance,
                    len(usable) * self.block,
                    0,
                    0,
                    before - start,
                    searched - before,
                    0.0,
                    searched - start,
                ]
            )
            return answer
        nearby = (
            [v for v in self.previous if np.linalg.norm(v.center - x) > 0.10]
            if self.kind != "stereo"
            else []
        )
        centers = np.array([x] + [v.center for v in nearby])
        rots = np.array([R] + [v.rotation for v in nearby])
        observations = [u] + [v.uv for v in nearby]
        edges = {(0, j + 1): match(d, v.desc) for j, v in enumerate(nearby)}
        rho = multiview(observations, self.K, rots, centers, edges)
        p, good, l = landmark_map(
            [u], self.K, rots[:1], centers[:1], rho[:1], self.kind
        )
        entry = Entry(pose[0], distance, R, x, o, u, d, p[0], good[0])
        self.previous.append(entry)
        self.buffer.append(entry)
        if len(self.buffer) == self.block:
            self.chunks.append(Block(self.buffer))
            self.buffer = []
        self.stats.append(
            [
                pose[0],
                distance,
                len(usable) * self.block,
                int(good[0].sum()),
                int((l[0] == 2).sum()),
                before - start,
                searched - before,
                monotonic() - searched,
                monotonic() - start,
            ]
        )
        return answer
