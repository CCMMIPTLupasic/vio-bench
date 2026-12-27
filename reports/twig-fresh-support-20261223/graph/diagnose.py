"""Offline-only checks using GT and LiDAR. No output consumed by replay."""

import os, csv
import numpy as np
from support import support
from replay import ROOT, HERE, cases, setup
from measure import reference
from bridge import bridge, Slerp, Rotation


def write(name, rows):
    with open(HERE / (name + ".csv"), "w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def lidar(a, n):
    with np.load("inputs/" + n + "_lidar.npz") as data:
        D = data["patch"].astype(float)
        ids = data["ids"]
    mask = ((D > 0).sum(1) >= 5) & (D.max(1) < 1.1 * np.where(D > 0, D, np.inf).min(1))
    v = np.zeros(len(a["points"]))
    v[ids[mask]] = np.nanmedian(np.where(D[mask] > 0, D[mask], np.nan), axis=1)
    return np.where((v > 0.025) & (v < 1), v, np.nan) * float(a["fxB"])


def run():
    depth = []
    pixel = []
    for s, n in cases():
        os.chdir(ROOT / s)
        a, m, *_, clock, gt = setup(n)
        _, sm, *_, short, _ = setup(n, 2)
        m &= np.isin(a["time"][a["s"]], short) & np.isin(a["time"][a["t"]], short)
        z = support(a)
        use = m & np.isfinite(z[:, 0]) & (a["age"] >= 6)
        g = a["gt"]
        t = a["time"]
        diff = (
            bridge(a, t).inv() * Slerp(g[:, 0], Rotation.from_quat(g[:, 4:]))(t)
        ).magnitude()
        for mode in ("slerp", "bridge"):
            ref = reference(a, mode)
            e = ref(a["target"])
            el = ref(a["target"] - z[:, 2:4])
            ef = ref(a["target"] - z[:, 6:8])
            k = use & np.isfinite(e + el + ef)
            if not k.any():
                continue
            pixel.append(
                dict(
                    series=s,
                    route=n,
                    platform="spot" if n.startswith("spot") else "car",
                    reference=mode,
                    N=k.sum(),
                    raw=int((e[k] > 2).sum()),
                    local=int((el[k] > 2).sum()),
                    frame=int((ef[k] > 2).sum()),
                    scatter=np.median(z[k, 0]),
                    shift=np.median(z[k, 1]),
                    rotation_gap_deg=np.median(np.rad2deg(diff)),
                )
            )
        if s != "first":
            continue
        L = lidar(a, n)
        ids = a["id"][m]
        track, first = np.unique(ids, return_index=True)
        age = np.zeros(len(L), int)
        np.maximum.at(age, ids, a["age"][m])
        ix = np.flatnonzero(
            np.isfinite(L[track]) & (age[track] >= 6) & np.isin(track, a["id"][sm])
        )
        target = L[track[ix]]
        for mode in [
            "initial",
            "short",
            "short_repeat",
            "long",
            "long_repeat",
            "local",
            "local_repeat",
            "frame_repeat",
            "weight_repeat",
            "late_repeat",
            "same_weight",
            "same_birth",
            "carry",
        ]:
            if mode == "initial":
                estimate = a["points"][track[ix], 3] * float(a["fxB"])
            else:
                folder = (
                    "controls"
                    if mode in ("same_weight", "same_birth", "carry")
                    else "runs"
                )
                stored = np.load(HERE / folder / f"{s}-{n}-{mode}.npz")
                idx = a["id"][sm if mode.startswith("short") else m]
                values = stored["estimate"]
                lookup = np.zeros(len(L))
                lookup[idx] = values
                np.testing.assert_array_equal(lookup[idx], values)
                estimate = lookup[track[ix]]
            err = np.abs(estimate - target)
            depth.append(
                dict(
                    route=n,
                    platform="spot" if n.startswith("spot") else "car",
                    mode=mode,
                    N=len(ix),
                    mae=err.mean(),
                    median=np.median(err),
                    p95=np.percentile(err, 95),
                    over1=(err > 1).mean(),
                    median_relative_depth=np.median(err / estimate),
                )
            )
    write("depth", depth)
    write("pixel", pixel)
    for group in ("car", "spot"):
        for method in ("slerp", "bridge"):
            rows = [
                r for r in pixel if r["platform"] == group and r["reference"] == method
            ]
            print(
                group,
                method,
                *[
                    round(sum(r[k] for r in rows) / sum(r["N"] for r in rows) * 100, 3)
                    for k in ("raw", "local", "frame")
                ],
                *[
                    np.median([r[k] for r in rows])
                    for k in ("scatter", "shift", "rotation_gap_deg")
                ],
            )


if __name__ == "__main__":
    run()
