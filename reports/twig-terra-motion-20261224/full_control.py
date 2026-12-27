from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from tools.native_joint.motion_bias import integrate
from ape_metric import rms, align, pairs
import csv, sys


def control(n):
    if "freeze" in sys.argv:
        base = Path("../twig-main-scale-20261223")
        a = np.load(base / "data" / (n + ".npz"))
        t = a["main_head"][:, 0]
        V = integrate(t, a["stamps"], a["rates"]).as_matrix()
        short = np.load(base / "paths" / (n + "_cal_anchors.npy"))
        np.savez_compressed(
            "control/" + n,
            time=t,
            body=V,
            cal=short,
            T=a["T"],
            gt=a["gt"],
            lever=a["lever"],
        )
    a = np.load("control/" + n + ".npz")
    t, V, L = a["time"], a["body"], a["cal"]
    T = a["T"]
    cam = V @ T[:3, :3]
    steps = cam[:-1, :, 2] * L[:, :1]
    pos = np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])
    pred = pos + np.einsum("ijk,k->ij", V, a["lever"] - T[:3, 3])
    j, i = pairs(t, a["gt"])
    gt = a["gt"][i, 1:4]
    return dict(
        name=n,
        poses=len(t),
        valid=int((L[:, 1] > 0).sum()),
        paired=len(j),
        ape=rms(align(pred[j], gt) - gt),
    )


if __name__ == "__main__":
    rows = [control(n) for n in ("rosario", "park", "garden")]
    with open("full_control.csv", "w") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)
