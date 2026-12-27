"""External Rosario v2 test of the field constraint on wheel odometry; no transfer of VIO scores."""

import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from tools.route_map.evaluate import align, rmse
from tools.route_map.night.lowcrop import estimate
from tools.route_map.night.row_prior import reference
from tools.route_map.night.steer import batch
from tools.route_map.night.terra import P
from tools.route_map.night.weather import FINAL

# Values from TF base_link -> camera_left and infra1 camera_info in ros_first.bin.
K = np.array(
    [[647.00646973, 0, 648.23236084], [0, 647.00646973, 350.12701416], [0, 0, 1.0]]
)
R = Rotation.from_quat([-0.572, 0.572, -0.4156, 0.4156])
L = np.array([0.549, -0.032, 1.189])
# robot x forward, y left, z up -> local right, down, forward
C = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])


def cloud(d, flat=False):
    ir = d["ir"]
    z = d["mm"] * 0.001
    y, x = np.indices(ir.shape)
    ry = (y * 3 - K[1, 2]) / K[1, 1]
    u = np.stack([(x * 3 - K[0, 2]) / K[0, 0], ry, np.ones_like(ry)], axis=-1)
    q = R.apply(u.reshape(-1, 3))
    if flat:
        z = L[2] / np.maximum(0.01, -q[:, 2])
    z = z.ravel()
    p = q * z[:, None] + L
    ok = (
        (z < 7.0)
        & (z > 0.5)
        & (abs(p[:, 1]) < 3.0)
        & (p[:, 0] > 0.0)
        & (p[:, 2] > -0.4)
        & (p[:, 2] < 1.5)
    )
    return np.einsum("ni,ji->nj", p[ok], C), ir.ravel()[ok].astype("f")


def generate(P=P):
    data = {k: [] for k in ("brightness", "height", "flat")}
    stamps = []
    indices = []
    for f in sorted((P / "v2").glob("*.npz"), key=lambda f: int(f.stem)):
        with np.load(f) as d:
            stamps.append(d["stamp"].item() * 1.0e-9)
            indices.append(int(f.stem))
            p, im = cloud(d)
            for k in data:
                if k == "flat":
                    p, im = cloud(d, True)
                data[k].append(
                    estimate(
                        p,
                        im,
                        np.array([0.0, 0.0, 1.0]),
                        np.array([0.0, 1.0, 0.0]),
                        k if k == "height" else "brightness",
                    )
                )
    np.savez(P / "v2obs.npz", stamps=stamps, indices=indices, **data)


def tracks(P=P):
    z = np.load(P / "v2nav.npz")
    tr = z["wheel"]
    r = (
        Rotation.from_matrix(C)
        * Rotation.from_quat(tr[:, 4:8])
        * Rotation.from_matrix(C).inv()
    )
    wheel = np.c_[tr[:, 0], np.einsum("ij,nj->ni", C, tr[:, 1:4]), r.as_quat()]
    g = [z["reach_" + str(i)] for i in [1, 2, 3]]
    times = g[0][1:-1, 0]
    assert all(np.all(np.diff(v[:, 0]) > 0) for v in g)
    times = times[
        (times >= max(v[0, 0] for v in g)) & (times <= min(v[-1, 0] for v in g))
    ]
    aligned = np.stack(
        [
            np.column_stack([np.interp(times, v[:, 0], h) for h in v[:, 1:3].T])
            for v in g
        ]
    )
    gt = reference(np.c_[times, aligned.mean(0)])
    return wheel, gt


def compare(wheel, gt, lo=0, hi=np.inf):
    m = (gt[:, 0] >= wheel[0, 0] + lo) & (
        gt[:, 0] <= min(wheel[0, 0] + hi, wheel[-1, 0])
    )
    y = gt[m, 1:3]
    x = np.stack(
        [np.interp(gt[m, 0], wheel[:, 0], v) for v in [wheel[:, 3], -wheel[:, 1]]],
        axis=1,
    )
    r, b = align(x, y)
    est = np.einsum("ij,ni->nj", r, x) + b
    e = np.linalg.norm(est - y, axis=1)
    v = est[25:] - est[:-25]
    u = y[25:] - y[:-25]
    use = np.linalg.norm(u, axis=1) > 1
    ang = np.degrees(
        np.arctan2(np.abs(v[:, 0] * u[:, 1] - u[:, 0] * v[:, 1]), (u * v).sum(1))
    )
    stats = dict(
        n=len(y),
        xy=rmse(e),
        p95=np.percentile(e, 95),
        yaw5=rmse(ang[use]),
        median5=np.median(ang[use]),
        motion=int(use.sum()),
        max=e.max(),
    )
    return stats, est, y


def evaluate(P=P):
    wheel, gt = tracks(P)
    d = np.load(P / "v2obs.npz")
    ids = np.searchsorted(wheel[:, 0], d["stamps"])
    ok = (ids < len(wheel)) & (ids > 0)
    ids = ids[ok]
    assert np.all(np.diff(ids) > 0)
    summary = {}
    for start in [0, 220] if P.name == "overnight" else [0]:
        off = np.searchsorted(wheel[:, 0], wheel[0, 0] + start)
        x = wheel[off:]
        sel = ids >= off
        vals = {}
        arrays = {}
        for k in ["wheel", "brightness", "height", "flat"]:
            if k == "wheel":
                out = x
                diag = np.zeros((len(x), 4))
            else:
                out, diag = batch(x, ids[sel] - off, d[k][ok][sel], FINAL)
            stats, est, y = compare(out, gt)
            vals[k] = dict(
                **stats,
                updates=int(diag[-1, 2]),
                max_yaw=np.degrees(abs(diag[:, 0])).max(),
            )
            arrays[k] = est
            arrays[k + "_diag"] = diag
            print(
                start,
                k,
                round(stats["xy"], 3),
                round(stats["yaw5"], 2),
                vals[k]["updates"],
                round(vals[k]["max_yaw"], 2),
            )
        summary[start] = vals
        np.savez(P / f"v2run_{start}.npz", gt=y, **arrays)
    (P / "v2result.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    generate()
    evaluate()
