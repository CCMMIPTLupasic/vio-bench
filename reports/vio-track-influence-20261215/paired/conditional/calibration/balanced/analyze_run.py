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


def read(z, f):
    return io.BytesIO(z.read(f))


def metrics(z, q):
    p = q.rsplit("/", 1)[0] + "/"
    a = json.loads(z.read(q))
    ds = a["ds"]
    run = p.split("/")[0]
    v = a["variant"]
    G = np.load(read(z, run + "/" + ds + ".npz"))
    gt, lever = G["gt"], G["lever"]
    poses = np.loadtxt(read(z, p + "live.txt"))
    t = poses[:, 0]
    assert (
        np.all(np.diff(t) > 0) and len(poses) == a["poses"] and np.isfinite(poses).all()
    )
    pos = poses[:, 1:4] + Rotation.from_quat(poses[:, 4:8]).apply(lever)
    j, i = pairs(t, gt)
    y = gt[i, 1:4]
    x = pos[j]
    e = np.linalg.norm(align(x, y) - y, axis=1)
    err = np.mean(e**2) ** 0.5
    if abs(a["APE"] - err) > 1.0e-5:
        raise AssertionError((p, a["APE"], err))
    assert len(j) == a["matches"]
    row = dict(
        run=run,
        ds=ds,
        variant=v,
        APE=err,
        n=len(x),
        fps=a["fps"],
        p95_ms=a["p95_ms"],
        peak=a["peak"],
        task=a["task"],
        length=np.linalg.norm(np.diff(x, axis=0), axis=1).sum(),
        reference=np.linalg.norm(np.diff(y, axis=0), axis=1).sum(),
        drift=np.linalg.norm((align(x, y) - y)[-1] - (align(x, y) - y)[0]),
    )
    if p + "offset.txt" in z.namelist():
        b = np.loadtxt(read(z, p + "offset.txt"))
        row.update(
            first=b[0, 1],
            p10=np.quantile(b[:, 1], 0.1),
            median=np.median(b[:, 1]),
            p90=np.quantile(b[:, 1], 0.9),
            end=b[-1, 1],
        )
    return row


def audit(archives):
    rows = []
    for arch in archives:
        with zipfile.ZipFile(arch) as z:
            assert z.testzip() is None
            for q in sorted(z.namelist()):
                if (
                    not q.endswith("/state.json")
                    or json.loads(z.read(q))["status"] != "done"
                ):
                    continue
                a = metrics(z, q)
                print(
                    a["run"],
                    a["ds"],
                    a["variant"],
                    *[
                        round(a[k], 3)
                        for k in ("APE", "fps", "length", "reference", "median", "end")
                        if k in a
                    ],
                )
                rows.append(a)
    with open("summary.csv", "w") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    audit(sys.argv[1:])
