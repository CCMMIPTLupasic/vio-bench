"""Frame-aligned robust weights. Basis rows follow disparity derivative and its normal."""

import numpy as np


def basis(par):
    length = np.linalg.norm(par, axis=-1)
    along = par / np.maximum(length[..., None], 1.0e-10)
    along[length < 1.0e-10] = [1.0, 0.0]
    across = np.stack([-along[..., 1], along[..., 0]], axis=-1)
    return np.stack([along, across], axis=-2), length >= 1.0e-10


def row_weights(e, pixel, kind, valid):
    s = pixel**2
    joint = 1 / (s + np.sum(e * e, axis=-1, keepdims=True))
    raw = 1 / (s + e * e)
    avg = raw.mean(axis=-1, keepdims=True)
    if kind == "split":
        w = raw
    elif kind == "mean":
        w = np.broadcast_to(avg, e.shape)
    elif kind == "trace":
        w = raw * (joint / avg)
    elif kind == "perp":
        w = np.broadcast_to(raw[..., 1:], e.shape)
    elif kind == "base":
        w = np.broadcast_to(joint, e.shape)
    else:
        raise ValueError(kind)
    return np.where(valid[..., None], w, joint)
