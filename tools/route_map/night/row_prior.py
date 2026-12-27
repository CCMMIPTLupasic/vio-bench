"""Experimental structural factor for parallel crop rows, no GNSS inside the estimator."""

import json
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation
from tools.route_map.evaluate import align, rmse, sensor
from tools.route_map.night.fields import unit
from tools.route_map.night.terra import P


def adjust(
    tr, ids, observations, mode="cloud", gain=0.2, threshold=0.17, tilt=True, step=2.0
):
    raw = Rotation.from_quat(tr[:, 4:8])
    down = raw.apply([0, 1, 0])
    current = np.zeros(3)
    target = current.copy()
    initial = []
    axis = None
    corrections = np.zeros((len(tr), 3))
    accepted = []
    for j, (i, q) in enumerate(zip(ids, observations)):
        s, straight, dx, dy, dz, bearing, peak, width, phase, conf, count = q
        d = np.array([dx, dy, dz])
        use = straight > 0.975 and np.linalg.norm(d) > 0.95
        if mode != "path":
            use = use and np.isfinite(peak) and peak > threshold and conf > 0.04
        if mode == "cloud" and use:
            d = unit(np.cos(bearing) * d + np.sin(bearing) * unit(np.cross(down[i], d)))
        if use:
            if axis is None:
                initial.append(d)
                if len(initial) >= 8:
                    axis = unit(np.median(initial, axis=0))
            if axis is not None:
                if d @ axis < 0:
                    d = -d
                err = np.cross(d, axis)
                rot = unit(err) * np.arcsin(min(1.0, np.linalg.norm(err)))
                if not tilt:
                    rot = down[i] * (rot @ down[i])
                if np.linalg.norm(rot - current) < np.deg2rad(22):
                    accepted.append(i)
                    target += gain * (rot - target)
        if j > 0:
            dt = tr[i, 0] - tr[ids[j - 1], 0]
            dr = target - current
            current += dr * min(
                1, np.deg2rad(step) * dt / max(np.linalg.norm(dr), 1.0e-10)
            )
        corrections[i : ids[j + 1] if j + 1 < len(ids) else len(tr)] = current
    out = tr.copy()
    out[:, 4:8] = (Rotation.from_rotvec(corrections) * raw).as_quat()
    out[1:, 1:4] = tr[0, 1:4] + np.cumsum(
        Rotation.from_rotvec(corrections[:-1]).apply(np.diff(tr[:, 1:4], axis=0)),
        axis=0,
    )
    return out, corrections, accepted


def reference(g):
    # Local ENU projection at the first latitude. Height unavailable.
    z = np.radians(g[0, 1])
    a = 6378137.0
    b = 0.00669437999014
    N = a / np.sqrt(1 - b * np.sin(z) ** 2)
    M = N * (1 - b) / (1 - b * np.sin(z) ** 2)
    return np.c_[
        g[:, 0] * 1.0e-9,
        N * np.cos(z) * np.radians(g[:, 2] - g[0, 2]),
        M * np.radians(g[:, 1] - g[0, 1]),
        g[:, 1] * 0.0,
    ]


def score(tr, g, lever=(0.06, -0.01, -0.37), return_data=False):
    ref = reference(g)
    t = tr[:, 0]
    ref = ref[(ref[:, 0] >= min(t)) & (ref[:, 0] <= max(t))]
    p = sensor(tr[:, 1:8], np.array(lever))
    x = np.stack([np.interp(ref[:, 0], t, v) for v in p.T], axis=1)
    y = ref[:, 1:]
    r, b = align(x, y)
    est = np.einsum("ni,ij->nj", x, r) + b
    e = est - y
    d = np.linalg.norm(e, axis=1)
    q = dict(
        count=len(y),
        proxy=rmse(d),
        p95=np.percentile(d, 95),
        xyz=[rmse(v) for v in e.T],
        rel5=rmse(np.linalg.norm(e[25:] - e[:-25], axis=1)),
        end=d[-1],
        scale=np.linalg.norm(y - y.mean(0)) / np.linalg.norm(x - x.mean(0)),
    )
    if return_data:
        return q, ref[:, 0], est, y
    return q


def study():
    with ZipFile(P / "four_rows.zip") as f:
        tr = np.loadtxt(f.open("camera.txt"))
        g = np.loadtxt(f.open("gps.csv"), delimiter=",")
    result = {"raw": score(tr, g)}
    for w in (3, 5, 8):
        z = np.load(P / f"corn_{w}.npz")
        for mode in ("path", "gate", "cloud"):
            for tilt in (True, False):
                a, cor, ok = adjust(tr, z["ids"], z["values"], mode, tilt=tilt)
                key = f"{w}_{mode}_{int(tilt)}"
                result[key] = dict(
                    **score(a, g),
                    updates=len(ok),
                    without_lever=score(a, g, (0.0, 0.0, 0.0))["proxy"],
                )
                if w == 5 and tilt:
                    np.savez(P / f"field_{mode}.npz", tr=a, cor=cor, ids=ok)
    for k, v in result.items():
        print(
            k,
            round(v["proxy"], 3),
            np.round(v["xyz"], 3),
            round(v["rel5"], 3),
            v.get("updates"),
        )
    (P / "fields.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    study()
