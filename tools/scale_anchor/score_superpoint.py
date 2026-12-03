"""Apply the saved independent scale donors to the additional SuperPoint/native-LK control."""

import argparse
import csv
from pathlib import Path
import h5py
import numpy as np
from anchor_replay import interpolate, readanchors, replay, rigid_rmse
from cross_replay import run as compare
from proxy_heading import simulate
from window_scores import load_truth


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for s in ("images", "ground", "motions", "heading", "results", "foundation"):
        ap.add_argument(s, type=Path)
    a = ap.parse_args()
    out = a.results / "superpoint-heading"
    out.mkdir(exist_ok=True)
    z = np.load(a.motions)
    with h5py.File(a.images) as f:
        traj, filled, bias = simulate(f, z, "sp100_landmarks", a.heading)
    ts, xyz = traj[:, 0], traj[:, 1:4]
    t, gt = load_truth(a.ground, z["T_P_C"] @ z["T_C_I"])
    sel = (t >= ts[0]) & (t <= ts[-1])
    t, gt = t[sel], gt[sel]
    orig = interpolate(ts, xyz, t)
    np.savetxt(out / "control.tum", traj, fmt="%.10f")
    np.savetxt(out / "matched.txt", np.column_stack((t, orig, gt)), fmt="%.10f")
    compare(
        out / "control.tum",
        out / "matched.txt",
        a.results / "cost/graph-600-every1-r1.csv",
        a.foundation,
        out / "cross-replay.csv",
    )
    rows = []
    for n in [120, 240, 600]:
        for phase in [0, 15, 30, 45, 60]:
            folder = a.results / "physical-phases"
            if n < 600:
                file = folder / f"n{n}-w15-phase{phase}.csv"
            elif phase:
                file = folder / f"w15-phase{phase}.csv"
            else:
                file = a.results / "cost/graph-600-every5-r1.csv"
            p, _, ad = replay(ts, xyz, readanchors(file))
            rows.append([n, phase, len(ad), rigid_rmse(interpolate(ts, p, t), gt)])
    with (out / "physical-phases.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["corners", "phase_steps", "updates", "APE_m"])
        writer.writerows(rows)
    xx = orig - orig.mean(0)
    yy = gt - gt.mean(0)
    u, s, v = np.linalg.svd(xx.T @ yy)
    scale = (s[:2].sum() + np.linalg.det(u @ v) * s[-1]) / np.sum(xx**2)
    print(
        "GT",
        len(t),
        "failed PnP steps",
        filled,
        "startup gyro",
        bias,
        "median tracked and inliers",
        np.median(z["counts"][:, 2:], axis=0),
    )
    print(
        "APE baseline",
        rigid_rmse(orig, gt),
        "oracle scale",
        scale,
        "Sim3 diagnostic",
        rigid_rmse(orig, gt, scale),
    )
    for n in [120, 240, 600]:
        print(
            "stereo",
            n,
            np.round(
                np.percentile([r[-1] for r in rows if r[0] == n], [0, 50, 100]), 4
            ),
        )


if __name__ == "__main__":
    main()
