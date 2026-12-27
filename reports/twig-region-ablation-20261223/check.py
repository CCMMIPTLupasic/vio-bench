import numpy as np


def load(n):
    return dict(np.load("inputs/" + n + ".npz"))


def pair(a, i):
    return a["obs"][a["cuts"][i] : a["cuts"][i + 1]].astype(float)
