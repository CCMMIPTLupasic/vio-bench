"""Additional controls chosen after seeing the local and uniform-shift results."""

from pathlib import Path
import numpy as np
from repeat import NAMES

EXTRA = ["past_" + x for x in NAMES] + ["fixed", "agree", "dynamic"]


def shifts(n, delta):
    hist = np.load("offsets/" + n + "-past.npy")
    votes = np.load("offsets/" + n + "-votes.npy")
    agree = np.zeros(len(delta))
    dynamic = agree.copy()
    prior = []
    for stamp, i, j, stereo, *b in votes:
        i, j = int(i), int(j)
        # Compare with previous stereo/parallax estimates, never with trajectory length.
        prior = [row for row in prior if row[0] >= stamp - 10]
        if len(prior) >= 10:
            _, d, g = np.median(prior, axis=0)
            if d * g > 0:
                agree[i:j] = np.sign(d) * min(abs(d), abs(g), 0.5)
            dynamic[i:j] = np.clip(stereo - d, -0.5, 0.5)
        b = np.array(b)
        if np.isfinite(b).sum() >= 2 and stereo != 0:
            prior.append((stamp, stereo, np.nanmedian(b)))
    more = np.column_stack((delta, hist, np.full(len(delta), -0.2), agree, dynamic))
    if n == "m3ed" and Path("offsets/m3ed-symmetric.npy").exists():
        more = np.c_[
            more,
            np.load("offsets/m3ed-next.npy")[:, [0, 2]],
            np.load("offsets/m3ed-symmetric.npy")[:, [0, 2]],
        ]
    return more


TREE = ["next_point", "next_joint", "symmetric_point", "symmetric_joint"]
