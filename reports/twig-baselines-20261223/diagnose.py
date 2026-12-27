"""Reference-only controls. No reference-derived estimate goes to the working algorithm."""

import numpy as np
from pathlib import Path
from study import save, lidar
from model import setup, norm, project, triangulate
from reference import camera


def check(path, bridge=True, age=4):
    a = dict(np.load(path))
    ref = dict(np.load("inputs/" + path.stem + "_truth.npz"))
    z = dict(np.load("calc/" + path.stem + str(age) + ".npz"))
    b = setup(a, age)
    np.testing.assert_array_equal(b["ids"], z["id"])
    R, P = camera(dict(a, gt=ref["gt"]), bridge)
    s = z["frame"]
    p = a["points"][z["id"]]
    t = s[:, None] + np.arange(1, age + 1)
    f = a["K"][0, 0]
    c = a["K"][:2, 2]
    rays = np.c_[(p[:, 1:3] - c) / f, np.ones(len(p))]
    Q = np.stack([(R[j].inv() * R[s]).apply(rays) for j in t.T], axis=1)
    H = np.stack([R[j].inv().apply(P[s] - P[j]) / a["fxB"] for j in t.T], axis=1)
    mask = np.isfinite(z["truth"])
    # Controlled replacements of motion and image observations on the same IDs.
    d = z["truth"]
    ideal = project(Q, H, d, f)
    fit = triangulate(Q, H, b["y"], f)
    pose = triangulate(b["q"], b["h"], ideal, f)
    own = triangulate(b["q"], b["h"], b["y"], f)
    cross = np.cross(Q, H)[:, :, :2]
    normal = cross / np.maximum(norm(cross)[:, :, None], 1e-10)
    err = b["y"] - ideal
    lateral = abs((err * normal).sum(-1))
    along = abs((err * normal[:, :, ::-1] * [1, -1]).sum(-1))
    rows = []
    for i in np.flatnonzero(mask):
        row = dict(
            clip=path.stem.split("-")[0],
            bridge=bridge,
            id=z["id"][i],
            age=age,
            frame=s[i],
            road=z["road"][i],
            range_m=a["fxB"] / d[i],
            cross=lateral[i, -1],
            along=along[i, -1],
            pixel=norm(err[i, -1]),
            parallax=norm(ideal[i, -1] - Q[i, -1, :2] / Q[i, -1, 2] * f),
            fallback=int(own[i] <= 0.5),
        )
        for k, value in dict(
            stereo=b["d"], median=z["d_median"], own=own, gt_pose=fit, ideal_image=pose
        ).items():
            row[k] = abs(d[i] / value[i] - 1) if value[i] > 0.5 else np.inf
        rows.append(row)
    return rows


if __name__ == "__main__":
    rows = [
        r
        for p in sorted(Path("inputs").glob("*-first.npz"))
        for bridge in (True, False)
        for r in check(p, bridge)
    ]
    save("oracle_points", rows)
    summary = []
    for group in ("car", "m3ed", "spot"):
        for bridge in (True, False):
            subset = [
                r
                for r in rows
                if r["bridge"] == bridge
                and (
                    (
                        r["clip"].startswith("spot")
                        if group == "spot"
                        else not r["clip"].startswith("spot")
                    )
                    if group != "m3ed"
                    else r["clip"] == group
                )
            ]
            for label, rr in [
                ("all", subset),
                ("bad", [r for r in subset if r["own"] > 0.2]),
                ("rest", [r for r in subset if r["own"] <= 0.2]),
            ]:

                def x(k):
                    return np.array([r[k] for r in rr])

                v = dict(
                    group=group,
                    bridge=bridge,
                    subset=label,
                    N=len(rr),
                    fallback=x("fallback").sum(),
                    parallax=np.median(x("parallax")),
                    cross=np.median(x("cross")),
                    along=np.median(x("along")),
                    pixel=np.median(x("pixel")),
                    pixels_over2=sum(x("pixel") > 2),
                )
                for k in ["stereo", "median", "own", "gt_pose", "ideal_image"]:
                    v[k] = np.median(x(k))
                    v[k + "_bad"] = sum(x(k) > 0.2)
                summary.append(v)
    save("oracle", summary)
