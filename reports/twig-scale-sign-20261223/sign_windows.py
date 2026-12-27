"""Scoring only. Do length changes counter the signed error for both classes?"""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from stats import save
from long_graph import NAMES


def run(tag, steps):
    rows = []
    for group in ["test_"] if tag == "test" else ["", "fresh_"]:
        for route in NAMES:
            n = group + route
            a = dict(np.load(f"inputs/{n}.npz"))
            gt = a["gt"]
            t = a["time"]
            p = np.column_stack([np.interp(t, gt[:, 0], v) for v in gt[:, 1:4].T])
            p += Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:]))(t).apply(a["T"][:3, 3])

            def chord(x):
                return np.linalg.norm(x[17:] - x[:-17], axis=1)

            ref = chord(p)
            base = np.load(f"paths/{n}_base_{steps}.npy")
            b = chord(base)
            q = chord(np.load(f"paths/{n}_base+cal_{steps}.npy"))
            for i in np.flatnonzero(ref > 0.5):
                rows.append(
                    dict(
                        tag=tag,
                        route=n,
                        steps=steps,
                        start=i,
                        base_error=b[i] / ref[i] - 1,
                        corrected_error=q[i] / ref[i] - 1,
                    )
                )
    for positive in (False, True):
        v = np.array(
            [
                [r["base_error"], r["corrected_error"]]
                for r in rows
                if (r["base_error"] > 0) == positive
            ]
        )
        if len(v):
            e, z = v.T
            print(
                tag,
                steps,
                "over" if positive else "under",
                len(v),
                int(sum(e * (z - e) < 0)),
                int(sum(abs(z) < abs(e))),
                len(set(r["route"] for r in rows if (r["base_error"] > 0) == positive)),
            )
    return rows


if __name__ == "__main__":
    save("chords", run("dev", 2) + run("test", 2) + run("test", 8))
