from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from frames import ROOT
from zipfile import ZipFile
from tools.native_joint.depth_motion import cloud, candidates
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import sys

cv2.setNumThreads(1)
f = 342.5251159667969
K = np.array(
    [[f, 0.0, 407.8915100097656], [0.0, f, 221.78985595703125], [0.0, 0.0, 1.0]]
)


def read(z, i):
    im, d = [
        cv2.imdecode(np.frombuffer(z.read(str(i * 4) + ext), "B"), -1)
        for ext in (".jpg", ".png")
    ]
    return im, d / 4000.0


def batch(args):
    lo, hi = args
    start = perf_counter()
    res = []
    with ZipFile(ROOT / "overnight/four_rows.zip") as z:
        V = Rotation.from_quat(np.loadtxt(z.open("camera.txt"))[::4, 4:]).as_matrix()
        for i in range(lo, hi + 1):
            im, d = read(z, i)
            cur = cloud(im, d, K)
            if i > lo:
                bank = candidates(prev, cur, V[i - 1].T @ V[i])
                res.append(bank)
            prev = cur
    print(lo, hi, round(perf_counter() - start, 2), flush=True)
    return res


if __name__ == "__main__":
    test = "all" in sys.argv
    spans = (
        [(k, min(k + 50, 899)) for k in range(0, 899, 50)]
        if test
        else [(225, 256), (585, 616)]
    )
    with ProcessPoolExecutor(3) as pool:
        a = np.array(sum(pool.map(batch, spans), []))
    np.save("banks.npy" if test else "test_bank.npy", a)
