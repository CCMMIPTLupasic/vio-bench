"""Sensitivity to nearest GT vs position interpolated at the camera clock."""

import json, sys
import numpy as np
from path_parts import here, load, score
from validate_usage import paired
from tools.track_influence.study import association


def run(source):
    traces, att, ref, rt, t = load(source)
    gt = np.load(here.parents[2] / "vio-window-study-20261212/m3ed.npz")["gt"]
    good = (t >= gt[0, 0]) & (t < gt[-1, 0])
    t = t[good]
    xyz = association(gt, t, max_gap=0.3)
    traces = {k: v[good] for k, v in traces.items()}
    for k in ("full", "pooled", "fresh"):
        if k not in traces:
            continue
        R = att["groups"][good][:-1] @ att[k][good][:-1].transpose(0, 2, 1)
        step = np.einsum("nij,nj->ni", R, np.diff(traces[k], axis=0))
        traces[k + "_mixed"] = np.vstack([np.zeros(3), np.cumsum(step, axis=0)])
    out = dict(
        poses=len(t), mean_abs_dt_ms=1000 * np.mean(abs(rt[good] - t)), scores={}
    )
    for k, x in traces.items():
        result = score(x, xyz)
        for sec in (2, 5, 10):
            stride = round(sec / np.median(np.diff(t)))
            i = np.arange(0, len(t), stride)

            def window(a):
                lengths = np.linalg.norm(np.diff(a[i], axis=0), axis=1)
                target = np.linalg.norm(np.diff(xyz[i], axis=0), axis=1)
                return np.column_stack([t[i[:-1]], t[i[1:]], abs(lengths - target)])

            w = window(x)
            result[str(sec)] = dict(
                mean_m=w[:, 2].mean(),
                median_m=np.median(w[:, 2]),
                **paired(window(traces["groups"]), w),
            )
        # Shift the start and fix endpoints within each clock comparison.
        phase = []
        for start in range(17):
            ix = np.arange(start, len(t), 17)

            def mean_err(path, reference):
                length = np.linalg.norm(np.diff(path[ix], axis=0), axis=1)
                target = np.linalg.norm(np.diff(reference[ix], axis=0), axis=1)
                return float(np.mean(abs(length - target)))

            phase.append(
                dict(
                    first=start,
                    interp_m=mean_err(x, xyz),
                    nearest_m=mean_err(x, ref[good]),
                )
            )
        result["phase"] = phase
        out["scores"][k] = result
        print(
            k,
            "interp",
            round(result["ape"], 4),
            round(result["2"]["mean_m"], 5),
            np.round(result["2"]["ci95_mm"], 3),
        )
    (here / "clocks.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    run(here / (sys.argv[1] if len(sys.argv) > 1 else "measured.zip"))
