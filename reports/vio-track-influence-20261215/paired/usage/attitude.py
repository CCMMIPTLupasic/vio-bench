"""M3ED only. Relative attitude from ground truth and emitted IMU orientations."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from path_parts import load

here = Path(__file__).parent


def analyze(source):
    _, rot, _, _, times = load(source)
    gt = np.load(here.parents[2] / "vio-window-study-20261212/m3ed.npz")["gt"]
    good = (times >= gt[0, 0]) & (times <= gt[-1, 0])
    t = times[good]
    G = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:8]))(t)
    stats = {}
    plot = dict(t=t - t[0])
    for key, R in rot.items():
        P = Rotation.from_matrix(R[good])
        stats[key] = {}
        plot[key] = np.degrees(((G[0].inv() * G).inv() * (P[0].inv() * P)).magnitude())
        for sec in [2, 5, 10, 20, 40]:
            step = round(sec / np.median(np.diff(t)))
            i = np.arange(0, len(t), step)
            err = np.degrees(
                (
                    (G[i[:-1]].inv() * G[i[1:]]).inv() * (P[i[:-1]].inv() * P[i[1:]])
                ).magnitude()
            )
            stats[key][str(sec)] = dict(
                n=len(err),
                mean=float(err.mean()),
                median=float(np.median(err)),
                p95=float(np.percentile(err, 95)),
            )
        stats[key]["relative_to_first"] = dict(
            last=float(plot[key][-1]), mean=float(plot[key].mean())
        )
        print(key, np.round([e["mean"] for e in stats[key].values()], 4))
    np.savez(here / "rotation.npz", **plot)
    (here / "attitude.json").write_text(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    analyze(here / (sys.argv[1] if len(sys.argv) > 1 else "measured.zip"))
