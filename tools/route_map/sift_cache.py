"""Reproducible CPU extraction from the independent keyframes."""

import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np


def extract(name):
    cv2.setNumThreads(1)
    z = np.load(name + ".npz")
    seq = ZipFile(name + "_images.zip")

    def one(i):
        start = perf_counter()
        a = cv2.imdecode(np.frombuffer(seq.read(str(i) + ".jpg"), np.uint8), 0)
        rho = cv2.imdecode(np.frombuffer(seq.read(str(i) + ".png"), np.uint8), -1)
        sift = cv2.SIFT_create(nfeatures=1150, contrastThreshold=0.015)
        k, d = sift.detectAndCompute(a, None)
        if not k:
            return (
                np.empty((0, 3), "f"),
                np.empty((0, 128), "B"),
                perf_counter() - start,
            )
        u = np.float32([q.pt for q in k])
        ix = np.rint(u / 3).astype(int).clip(0, np.array(rho.shape[::-1]) - 1)
        return (
            np.c_[u, rho[ix[:, 1], ix[:, 0]] / np.float32(4000)],
            d.astype("B"),
            perf_counter() - start,
        )

    with ThreadPoolExecutor(3) as pool:
        xy, des, t = zip(*pool.map(one, z["ids"]))
    np.savez(
        name + "_sift.npz",
        cuts=np.cumsum([0] + list(map(len, des))),
        rows=np.vstack(xy),
        des=np.vstack(des),
        timing=t,
    )
    print(name, len(t), sum(map(len, des)), np.median(t))


if __name__ == "__main__":
    extract(sys.argv[1])
