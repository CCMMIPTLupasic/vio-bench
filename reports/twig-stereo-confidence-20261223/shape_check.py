"""Post-hoc shape only. Never imported by the solver."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from ape_metric import align, rms
from stats import read, save


def shape(p, ref):
    y = ref - ref.mean(0)
    x = align(p, ref) - ref.mean(0)
    factor = np.sum(x * y) / np.sum(x * x)
    return rms(factor * x - y)


def check():
    out = []
    for tag in ("screen", "fresh"):
        table = read(tag)
        for t in ["2"] if tag == "screen" else ["2", "8"]:
            d = {(r["route"], r["mode"]): r for r in table if r["steps"] == t}
            for n in sorted({k[0] for k in d}):
                a = np.load("inputs/" + n + ".npz")
                gt = a["gt"]
                ref = np.column_stack(
                    [np.interp(a["time"], gt[:, 0], p) for p in gt[:, 1:4].T]
                )
                ref += Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:]))(a["time"]).apply(
                    a["T"][:3, 3]
                )
                b, h, q = [
                    shape(np.load(f"paths/{n}_{m}_{t}.npy"), ref)
                    for m in ["base", "early_stereo", "native"]
                ]
                s0, s1 = [float(d[n, m]["signed2"]) for m in ("base", "native")]
                out.append(
                    dict(
                        route=n,
                        steps=t,
                        baseline_signed=s0,
                        native_signed=s1,
                        shift_pp=s1 - s0,
                        shape_base=b,
                        shape_half=h,
                        shape_quarter=q,
                        vs_base_pct=100 * (q / b - 1),
                        vs_half_pct=100 * (q / h - 1),
                    )
                )
            rows = out[-6:]
            for key in ("shift_pp", "vs_base_pct", "vs_half_pct"):
                v = np.array([r[key] for r in rows])
                print(tag, t, key, v.round(3), round(v.mean(), 3))
    save("shape", out)


if __name__ == "__main__":
    check()
