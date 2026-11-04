"""Speed error of estimated trajectories against ROVER prism GT (|Δp| over fixed windows, no scale alignment).

Speed is invariant to the rigid alignment, so no SE(3)/Sim(3) fit is needed; the estimated IMU poses are moved to the
prism with the lever arm (p_prism = p + R t, as eval/evaluate.py) because during turns the IMU and the prism move
differently (|t| = 0.45 m). GT samples that repeat the previous position (stalled total-station stream) are dropped.

    pixi run python eval/speed_eval.py --gt data/rover/<seq>/gt_tum.txt --est LABEL=traj_tum.txt ... \
        [--lever-arm-calib data/rover/calib_t265.yaml] [--json out.json]
"""
import argparse
import json

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

WINDOWS = (1.0, 3.0)
MIN_V = 0.1   # m/s, slower GT windows are skipped (relative error undefined)


def load_tum(path):
    a = np.loadtxt(path, ndmin=2)
    a = a[np.argsort(a[:, 0])]
    a = a[np.all(np.isfinite(a), axis=1)]
    return a[:, 0], a[:, 1:4], a[:, 4:8]


def interp(t, p, ts):
    return np.stack([np.interp(ts, t, p[:, i]) for i in range(3)], 1)


def speed_errors(tg, pg, te, pe):
    out = {}
    for W in WINDOWS:
        ts = np.arange(max(tg[0], te[0]), min(tg[-1], te[-1]) - W, W)
        vg = np.linalg.norm(interp(tg, pg, ts + W) - interp(tg, pg, ts), axis=1) / W
        ve = np.linalg.norm(interp(te, pe, ts + W) - interp(te, pe, ts), axis=1) / W
        m = vg > MIN_V
        rel = np.abs(ve[m] - vg[m]) / vg[m]
        out[f"{W:g}s"] = dict(rel_med=float(np.median(rel)), rel_p90=float(np.percentile(rel, 90)),
                             ratio_med=float(np.median(ve[m] / vg[m])), n=int(m.sum()),
                             span_s=float(ts[-1] - ts[0]) if len(ts) else 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--est", nargs="+", required=True, metavar="LABEL=PATH")
    ap.add_argument("--lever-arm-calib", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    tg, pg, _ = load_tum(a.gt)
    keep = np.r_[True, np.any(np.diff(pg, axis=0) != 0, axis=1)]
    tg, pg = tg[keep], pg[keep]
    arm = np.array(yaml.safe_load(open(a.lever_arm_calib))["prism"]["position_in_imu"]) if a.lever_arm_calib else None
    res = {}
    for item in a.est:
        label, path = item.split("=", 1)
        te, pe, q = load_tum(path)
        if arm is not None:
            pe = pe + Rotation.from_quat(q).apply(arm)
        res[label] = speed_errors(tg, pg, te, pe)
        r1, r3 = res[label]["1s"], res[label]["3s"]
        print(f"{label:28s} 1s: med {r1['rel_med']:.3f} p90 {r1['rel_p90']:.3f} ratio {r1['ratio_med']:.2f} | "
              f"3s: med {r3['rel_med']:.3f} p90 {r3['rel_p90']:.3f} ratio {r3['ratio_med']:.2f} | span {r1['span_s']:.0f} s")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
