"""Run the project's own OnlineHeading on a replaceable stereo-PnP visual frontend."""

import argparse
import csv
import importlib.util
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from anchor_replay import (
    Anchor,
    calibrate_stereo,
    interpolate,
    readanchors,
    replay,
    rigid_rmse,
)
from window_scores import integrate, load_truth


def simulate(data, raw, field, heading_file):
    spec = importlib.util.spec_from_file_location("bench_heading", heading_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ic = np.linalg.inv(raw["T_C_I"])
    stamps = raw["stamps"]
    core = module.OnlineHeading(stamps[0], ic, ic[:3, :3] @ np.array([0, -1, 0.0]))
    it = data["ovc/imu/ts"][:] * 1e-6
    rates = data["ovc/imu/omega"][:]
    usable = (
        np.isfinite(rates).all(axis=1)
        & (it >= stamps[0] - 1.0)
        & (it <= stamps[-1] + 1)
    )
    it, order = np.unique(it[usable], return_index=True)
    rates = rates[usable][order]
    steps = raw["T"][:, list(raw["methods"]).index(field)]
    ci = raw["T_C_I"]
    pose = np.eye(4)
    prev = None
    cursor = 0
    velocity = np.zeros(3)
    records = []
    filled = 0
    for k, t in enumerate(stamps):
        while cursor < len(it) and it[cursor] <= t:
            core.push_imu(it[cursor], rates[cursor])
            cursor += 1
        if k:
            rel = steps[k - 1]
            if np.isfinite(rel).all():
                velocity = pose[:3, :3] @ rel[:3, 3]
                pose = pose @ rel
            else:
                filled += 1
                pose[:3, 3] += velocity
                gyro = raw["gyro_rot"][k - 1]
                if np.isfinite(gyro).all():
                    pose[:3, :3] = pose[:3, :3] @ gyro
        body = pose @ ci
        rec = core.update(t, prev, body)
        prev = body
        if rec:
            T = rec["heading"]
            records.append(
                np.r_[t, T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()]
            )
    return np.array(records), filled, core.bias_source


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for n in ("data", "motions", "gt", "foundation", "heading_file", "outdir"):
        ap.add_argument(n)
    ap.add_argument("--visual", default="dense_corrected")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(exist_ok=True, parents=True)
    raw = np.load(a.motions)
    full_t = raw["stamps"]
    fvio = readanchors(a.foundation)
    with h5py.File(a.data) as d:
        traj, fills, bias = simulate(d, raw, a.visual, a.heading_file)
    np.savetxt(out / "control.tum", traj, fmt="%.10f")
    ts = traj[:, 0]
    xyz = traj[:, 1:4]
    gt_t, gt_p = load_truth(a.gt, raw["T_P_C"] @ raw["T_C_I"])
    use = (gt_t >= ts[0]) & (gt_t <= ts[-1])
    t = gt_t[use]
    gt = gt_p[use]
    base = interpolate(ts, xyz, t)
    late = t >= 60.0

    def scores(pos):
        pred = interpolate(ts, pos, t)
        return [
            rigid_rmse(pred, gt),
            rigid_rmse(pred[late], gt[late]) if late.sum() > 3 else np.nan,
        ]

    rows = [["control", 0, 0, 0, 1.0, *scores(xyz)]]
    np.savetxt(
        out / "matched.txt",
        np.column_stack((t, base, gt)),
        fmt="%.10f",
        header="t est_x est_y est_z gt_x gt_y gt_z",
    )
    all_sources = {"foundation_archive": fvio}
    for method in ["sparse_joint", "sparse_autocal", "sparse_shrink"]:
        m = list(raw["methods"]).index(method)
        pos, valid = integrate(raw["T"][:, m], raw["gyro_rot"], raw["T_C_I"])
        arr = []
        # Donor generation accesses only its own positions and validity.
        for f in fvio:
            aa, b = f.start, f.end
            if aa < full_t[0] or b > full_t[-1] + 1e-8:
                continue
            lo = np.searchsorted(full_t, aa + 1e-8, side="right") - 1
            hi = np.searchsorted(full_t, b - 1e-8)
            if not valid[lo:hi].all():
                continue
            chord = np.linalg.norm(
                np.diff(interpolate(full_t, pos, [aa, b]), axis=0)[0]
            )
            arr.append(Anchor(aa, b, chord, b))
        all_sources[method] = arr
        with (out / (method + ".csv")).open("w") as f:
            w = csv.writer(f)
            w.writerow(["start_s", "end_s", "metric_chord_m", "available_s"])
            w.writerows([[v.start, v.end, v.metres, v.available] for v in arr])
    for provider, anchors in all_sources.items():
        lookup = {round(w.start, 6): w for w in anchors}
        for stride in [1, 3, 5, 10]:
            selected = [
                lookup[round(f.start, 6)]
                for f in fvio[::stride]
                if round(f.start, 6) in lookup
            ]
            for lag in [0.0, 1.8]:
                pos, g, ad = replay(ts, xyz, selected, lag=lag)
                rows.append([provider, stride, lag, len(ad), g[-1], *scores(pos)])
                if provider == "sparse_shrink":
                    combined = calibrate_stereo(anchors, fvio, stride, lag)
                    pos, g, ad = replay(ts, xyz, combined)
                    rows.append(
                        [
                            "sparse_shrink+foundation_archive",
                            stride,
                            lag,
                            len(ad),
                            g[-1],
                            *scores(pos),
                        ]
                    )
    with (out / "summary.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "source",
                "stride",
                "extra_lag_s",
                "updates",
                "last_gain",
                "APE_m",
                "late_APE_m",
            ]
        )
        w.writerows(rows)
    phases = []
    for stride in (3, 5, 10):
        for phase in range(stride):
            for policy in (
                "foundation_archive",
                "sparse_shrink",
                "sparse_shrink+foundation_archive",
            ):
                if "+" in policy:
                    candidates = calibrate_stereo(
                        all_sources["sparse_shrink"], fvio[phase:], stride, 1.8
                    )
                else:
                    lookup = {round(w.start, 6): w for w in all_sources[policy]}
                    candidates = [
                        lookup[round(f.start, 6)]
                        for f in fvio[phase::stride]
                        if round(f.start, 6) in lookup
                    ]
                pos, g, ad = replay(
                    ts,
                    xyz,
                    candidates,
                    lag=1.8 if policy == "foundation_archive" else 0.0,
                )
                phases.append([policy, stride, phase, len(ad), *scores(pos)])
    with (out / "phase_sensitivity.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["source", "stride", "phase", "updates", "APE_m", "late_APE_m"])
        w.writerows(phases)
    print(
        "frames",
        len(ts),
        "GT",
        len(t),
        "gyro bias",
        bias,
        "visual fallback steps",
        fills,
        "control",
        rows[0][-2:],
    )


if __name__ == "__main__":
    main()
