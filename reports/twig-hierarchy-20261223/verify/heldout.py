"""Diagnostic at reference geometry only. Do offsets transfer to disjoint points?"""

import numpy as np
from scipy.spatial.distance import cdist
from variance import sample
from tools.native_joint.hierarchy import cells
from collect import ROUTES
from experiment import save


def one(n):
    v = np.load("models/" + n + "-var.npy")
    model = np.load("models/" + n + ".npz")
    a, _, pair, _ = sample(n, model["centre"])
    forward = a[:, 11] < a[:, 12]
    a = a[forward]
    pair = pair[forward]
    # Use source coordinates alone for splitting. No feature computed from a held-out target.
    xy = a[:, 13:15]
    c = cells(np.c_[xy, xy])
    raw = a[:, :2]
    fix = np.clip(raw, -3 * model["global"][0, :2], 3 * model["global"][0, :2])
    records = []
    for k in np.unique(pair):
        ix = np.flatnonzero(pair == k)
        if len(ix) < 6:
            continue
        pos = xy[ix]
        far = cdist(pos, pos) >= 20.0
        same = c[ix, None] == c[None, ix]
        for j, i in enumerate(ix):
            use = far[j]
            if use.sum() < 5:
                continue
            local = use & same[j]
            count = local.sum()
            est = []
            for d, (f, t) in enumerate(v):
                # Exact Gaussian conditional mean for the two-level random intercept.
                groups, inv, cnt = np.unique(
                    c[ix[use]], return_inverse=True, return_counts=True
                )
                sums = np.bincount(inv, fix[ix[use], d])
                rem = 1 - f - t
                b = (
                    f
                    * np.sum(sums / (rem + cnt * t))
                    / (1 + f * np.sum(cnt / (rem + cnt * t)))
                )
                loc = t * (fix[ix[local], d].sum() - count * b) / (rem + count * t)
                est.extend([raw[i, d], b, b + loc])
            records.append([k, count, *est])
    a = np.array(records)
    out = []
    for subset, sel in [("all", np.ones(len(a), bool)), ("supported", a[:, 1] >= 2)]:
        for i, name in enumerate(["along", "cross"]):
            y, b, h = a[sel, 2 + 3 * i : 5 + 3 * i].T
            rms = lambda x: np.sqrt(np.mean(x * x))
            out.append(
                dict(
                    route=n,
                    subset=subset,
                    axis=name,
                    n=len(y),
                    pairs=len(np.unique(a[sel, 0])),
                    independent=rms(y),
                    pair=rms(y - b),
                    both=rms(y - h),
                    sign=np.mean(y * h > 0),
                    sign_pair=np.mean(y * b > 0),
                    corr=np.corrcoef(y, h)[0, 1],
                )
            )
    return out


if __name__ == "__main__":
    save("heldout", sum(map(one, ROUTES), []))
