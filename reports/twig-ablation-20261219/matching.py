"""Recompute rigid APE independently of the ClearML runner, using the explicitly retained timestamps."""

import sys, json, zipfile, io, csv
import numpy as np
from scipy.spatial.transform import Rotation


def align(x, y):
    a = x.mean(0)
    b = y.mean(0)
    U, s, V = np.linalg.svd(np.einsum("ij,ik->jk", x - a, y - b))
    U[:, -1] *= np.sign(np.linalg.det(U @ V))
    return np.einsum("ij,jk->ik", x - a, U @ V) + b


def pairs(t, gt):
    idx = t.searchsorted(gt[:, 0])
    a = np.maximum(0, idx - 1)
    b = np.minimum(len(t) - 1, idx)
    j = np.where(abs(t[a] - gt[:, 0]) <= abs(t[b] - gt[:, 0]), a, b)
    dt = abs(t[j] - gt[:, 0])
    order = np.lexsort((np.arange(len(gt)), dt, j))
    i = order[np.r_[True, np.diff(j[order]) > 0]]
    i = i[dt[i] < 0.08]
    return j[i], i


