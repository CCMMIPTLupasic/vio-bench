"""Horizontal-only sensitivity to the unverified antenna arm and reference frame."""

from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation
from tools.route_map.evaluate import align, rmse, sensor
from tools.route_map.night.fields import unit
from tools.route_map.night.row_prior import reference
from tools.route_map.night.terra import P


def xy(tr, g, lever=(0.06, -0.01, -0.37), orient="initial", details=False):
    ref = reference(g)
    t = tr[:, 0]
    ref = ref[(ref[:, 0] >= min(t)) & (ref[:, 0] <= max(t))]
    p = sensor(tr[:, 1:8], np.array(lever))
    if orient == "initial":
        down = Rotation.from_quat(tr[0, 4:8]).apply([0, 1, 0])
    elif orient == "mean":
        down = unit(Rotation.from_quat(tr[:, 4:8]).apply([0, 1, 0]).mean(0))
    else:
        raise ValueError(orient)
    forward = unit(np.cross([1, 0, 0], down))
    left = np.cross(forward, down)
    x = np.stack(
        [np.interp(ref[:, 0], t, np.einsum("ni,i->n", p, v)) for v in (forward, left)],
        axis=1,
    )
    y = ref[:, 1:3]
    R, b = align(x, y)
    est = np.einsum("ni,ij->nj", x, R) + b
    e = est - y
    d = np.linalg.norm(e, axis=1)
    q = dict(
        count=len(y),
        xy=rmse(d),
        p95=np.percentile(d, 95),
        along=rmse(e[:, 0]),
        lateral=rmse(e[:, 1]),
        max=d.max(),
        end=d[-1],
    )
    if details:
        return q, ref[:, 0], est, y
    return q


if __name__ == "__main__":
    with ZipFile(P / "four_rows.zip") as f:
        tr = np.loadtxt(f.open("camera.txt"))
        g = np.loadtxt(f.open("gps.csv"), delimiter=",")
    for n in ("raw", "path", "gate", "cloud"):
        t = tr if n == "raw" else np.load(P / ("field_" + n + ".npz"))["tr"]
        for lever in ([0.0, 0.0, 0.0], [0.06, -0.01, -0.37]):
            print(
                n,
                lever[0],
                *[round(v, 3) for v in xy(t, g, lever).values()],
                round(xy(t, g, lever, "mean")["xy"], 3),
            )
