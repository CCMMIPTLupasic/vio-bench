#!/usr/bin/env python
"""Diagnostic dashboard for VIO runs on one ROVER sequence: everything needed to see WHY a run is good or bad.

One figure per sequence, all given runs overlaid (fixed colour per run). Panels (a panel is skipped when no run has
the data it needs):
  map            top view, GT vs runs (SE(3)-aligned prism point, like eval/evaluate.py) + zoom on the first 60 s
  error          |position error| vs time; horizontal and vertical components
  speed          GT speed (smoothing spline) vs speed of each run's aligned trajectory (solid) and, if logged, the
                 filter's own velocity state |v| (dashed)
  heading        course error = direction of travel of the run minus GT direction of travel (moving only)
  attitude       roll / pitch of each run's body frame vs the VN-100 AHRS; yaw vs VN-100 with the constant offset
                 removed (drift)
  acceleration   tangential / radial acceleration: GT (spline), T265 accelerometer minus gravity (VN-100 tilt),
                 and each run's trajectory (2nd derivative of the aligned path); low-passed
  raw IMU        T265 |a| - g and |omega| (what the estimator sees), VI-init moments of the runs
  bias           accelerometer / gyro bias states (MASt3R-Fusion states.txt, VIGS kf_states.npz)
  scale          MASt3R-Fusion keyframe Sim(3) scale, D435i/MASt3R pointmap scale, DBA-Fusion online a
  keyframes      number of keyframes vs time
  RPE            translation drift per segment length (eval_local metrics.json of each run)
Conventions as eval/orientation_rover.py: body B = prism / VN-100 frame (x forward, y left, z up); the ROVER GT xy is
left-handed, so it is mirrored in y here (APE unchanged to < 0.02 m).

usage: pixi run python eval/vio_diag.py --seq park_2023-07-31 --run "DBAF depth_fix=results/.../depth_fix" \
           --run "M3F vi=results/.../m3f_vi" [--out results/diag/park_2023-07-31.png] [--tmax 440]
A run dir needs traj_tum.txt (T265 IMU pose, TUM); optional: run_stats.json, states.txt, kf_states.npz,
depth_scale.txt, ab.txt, eval_local/**/metrics.json.
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools/rover"))
from accel_rover import gt_kinematics, imu_linear, lowpass  # noqa: E402
from orientation_rover import G, interp_R, load_calib, load_t265_imu, load_vn100, rpy, wrap  # noqa: E402
import render_video as rv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#9b59b6", "#c0392b", "#d4a017", "#17a2b8", "#7f8c8d"]
GT_C, MUTED, GRID = "#222222", "#6b6a64", "#e4e3de"
FC = 0.5          # Hz, low-pass for derivatives / accelerations
MIN_SPEED = 0.15  # m/s


def mirror(p):
    return p * [1, -1, 1]


def load_run(label, d, gt_t, gt_p, lever, R_imu_B):
    d = Path(d)
    e = np.loadtxt(d / "traj_tum.txt", ndmin=2)
    e = e[np.concatenate([[True], np.diff(e[:, 0]) > 0])]
    R_wI = Rot.from_quat(e[:, 4:8])
    p_prism = e[:, 1:4] + R_wI.apply(lever)
    ok = (gt_t >= e[0, 0]) & (gt_t <= e[-1, 0])
    q = rv.interp_pos(e[:, 0], p_prism, gt_t[ok], 0.5)
    m = ~np.isnan(q[:, 0])
    R, t, _ = rv.umeyama(q[m], gt_p[ok][m], False)
    r = dict(label=label, dir=d, t=e[:, 0], p=p_prism @ R.T + t, R_wB=Rot.from_matrix(R).as_matrix() @ R_wI.as_matrix() @ R_imu_B)
    err = np.linalg.norm(gt_p[ok][m] - (q[m] @ R.T + t), axis=1)
    r["ape"] = float(np.sqrt(np.mean(err ** 2)))
    r["stats"] = json.load(open(d / "run_stats.json")) if (d / "run_stats.json").exists() else {}
    if (d / "states.txt").exists():                                   # MASt3R-Fusion
        s = np.loadtxt(d / "states.txt", ndmin=2)
        s = s[np.argsort(s[:, 0], kind="stable")]
        r["vel"] = (s[:, 0], s[:, 4:7] @ R.T)
        r["scale"] = (s[:, 0], s[:, 7], "keyframe Sim(3) scale")
        r["bias_a"], r["bias_g"] = (s[:, 0], s[:, 8:11]), (s[:, 0], s[:, 11:14])
        r["nkf"] = (s[:, 0], s[:, 3])
    if (d / "kf_states.npz").exists():                                # VIGS-SLAM
        z = np.load(d / "kf_states.npz")
        r["vel"] = (z["t"], z["vel_w"] @ R.T)
        r["bias_g"], r["bias_a"] = (z["t"], z["bias_g_a"][:, :3]), (z["t"], z["bias_g_a"][:, 3:])
        r["nkf"] = (z["t"], np.arange(1, len(z["t"]) + 1))
    if (d / "depth_scale.txt").exists() and (d / "raw_result.txt").exists():   # frame_id -> t via the raw rows
        ds = np.loadtxt(d / "depth_scale.txt", ndmin=2)
        raw = np.loadtxt(d / "raw_result.txt", ndmin=2)
        fid_t = dict(zip(raw[:, 15].astype(int), raw[:, 0]))
        tt = np.array([fid_t.get(int(f), np.nan) for f in ds[:, 0]])
        r["depth_scale"] = (tt, ds[:, 1])
    if (d / "ab.txt").exists():                                       # DBA-Fusion online a, b
        ab = np.loadtxt(d / "ab.txt", ndmin=2)
        r["scale"] = (ab[:, 0], ab[:, 1], "online a (inverse-depth prior)")
    mj = glob.glob(str(d / "eval_local/**/metrics.json"), recursive=True)
    if mj:
        m_ = json.load(open(mj[0]))["methods"]
        r["metrics"] = next(iter(m_.values()))
    return r


def kinematics(t, p, step=0.1):
    """Uniform grid, smoothed speed, heading, tangential / radial acceleration of a horizontal path."""
    tg = np.arange(t[0], t[-1], step)
    pg = np.stack([np.interp(tg, t, p[:, k]) for k in range(3)], 1)
    if len(tg) < 30:
        return None
    ps = lowpass(tg, pg, FC)
    v = np.gradient(ps, step, axis=0)
    a = np.gradient(v, step, axis=0)
    spd = np.linalg.norm(v[:, :2], axis=1)
    u = v[:, :2] / np.maximum(spd, 1e-6)[:, None]
    return dict(t=tg, spd=spd, head=np.arctan2(v[:, 1], v[:, 0]), at=(a[:, :2] * u).sum(1),
                ar=u[:, 0] * a[:, 1] - u[:, 1] * a[:, 0], vz=v[:, 2])


def style(ax, title, ylabel=None, xlabel="t, s"):
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.grid(color=GRID, lw=0.7)
    for s in ax.spines.values():
        s.set_visible(False)


def vi_init_lines(ax, runs, t0):
    for r in runs:
        s = r["stats"].get("vi_init_s")
        if s is not None:
            ax.axvline(s + (r["t"][0] - t0) * 0, color=r["c"], lw=0.8, ls=":")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--run", action="append", required=True, help="label=dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tmax", type=float, default=None)
    ap.add_argument("--title", default=None)
    a = ap.parse_args()
    seq = a.seq
    calib = yaml.safe_load(open(ROOT / "data/rover/calib_t265.yaml"))
    lever = np.array(calib["prism"]["position_in_imu"])
    R_imu_B = load_calib()
    g = np.loadtxt(ROOT / "data/rover" / seq / "gt_tum.txt")
    gt_t, gt_p = g[:, 0], mirror(g[:, 1:4])
    t0 = gt_t[0]
    runs = []
    for k, spec in enumerate(a.run):
        label, d = spec.split("=", 1)
        r = load_run(label, d, gt_t, gt_p, lever, R_imu_B)
        r["c"] = PALETTE[k % len(PALETTE)]
        r["diverged"] = not np.isfinite(r["ape"]) or r["ape"] > 50
        r["kin"] = None if r["diverged"] else kinematics(r["t"], r["p"])
        runs.append(r)
        print(f"{label}: APE {r['ape']:.2f} m, {len(r['t'])} poses", flush=True)

    tg, _, spd_gt, at_gt, ar_gt, _ = gt_kinematics(seq)          # GT (mirrored-y inside load_gt)
    at_gt, ar_gt = lowpass(tg, at_gt, FC), lowpass(tg, ar_gt, FC)
    gk = kinematics(gt_t, gt_p, 0.1)
    have_vn = (ROOT / "data/rover" / seq / "aux/vn100_imu.txt").exists()
    t_i, acc_i, gyr_i = load_t265_imu(seq, R_imu_B)
    if have_vn:
        t_v, R_v, _, _ = load_vn100(seq)
        idx = np.clip(np.searchsorted(t_v, t_i), 0, len(t_v) - 1)
        lin_i = lowpass(t_i, imu_linear(t_i, acc_i, R_v[idx]), FC)
        rpy_v = np.stack(rpy(R_v), 1)
    T = lambda t: np.asarray(t) - t0  # noqa: E731
    tmax = a.tmax or T(gt_t[-1])

    panels = ["map", "map60", "err", "err_hv", "speed", "heading", "rollpitch", "yaw", "acc_t", "acc_r", "imu",
              "bias_a", "bias_g", "scale", "nkf", "rpe"]
    has = lambda key: any(key in r for r in runs)  # noqa: E731
    skip = {"bias_a": not has("bias_a"), "bias_g": not has("bias_g"), "scale": not (has("scale") or has("depth_scale")),
            "nkf": not has("nkf"), "rpe": not has("metrics"), "rollpitch": not have_vn, "yaw": not have_vn}
    panels = [p for p in panels if not skip.get(p, False)]
    rows = 1 + (len(panels) - 2 + 1) // 2
    fig = plt.figure(figsize=(17, 3.9 * (rows - 1) + 7.5), facecolor="#fcfcfb")
    gs = fig.add_gridspec(rows, 2, height_ratios=[2.0] + [1] * (rows - 1), hspace=0.45, wspace=0.13,
                          top=1 - 0.6 / (3.9 * (rows - 1) + 7.5), bottom=0.03)
    axes = {"map": fig.add_subplot(gs[0, 0]), "map60": fig.add_subplot(gs[0, 1])}
    for i, p in enumerate(panels[2:]):
        axes[p] = fig.add_subplot(gs[1 + i // 2, i % 2])
    plt.rcParams.update({"font.size": 9})

    # --- maps
    for key, tlim, ttl in (("map", 1e9, "Top view, SE(3)-aligned to GT (prism point)"), ("map60", 60, "First 60 s")):
        ax = axes[key]
        m = T(gt_t) <= tlim
        ax.plot(gt_p[m, 0], gt_p[m, 1], color=GT_C, lw=3, label="GT (total station)", solid_capstyle="round")
        for r in runs:
            k = T(r["t"]) <= tlim
            ax.plot(r["p"][k, 0], r["p"][k, 1], color=r["c"], lw=1.3, label=f"{r['label']}: " + ("DIVERGED (APE %.3g m), only on the map" % r["ape"] if r["diverged"] else f"APE {r['ape']:.2f} m"))
        ax.plot(*gt_p[0, :2], "o", color=GT_C, ms=8)
        lo, hi = gt_p[m, :2].min(0), gt_p[m, :2].max(0); pad = 0.15 * (hi - lo).max() + 1.5
        ax.set_xlim(lo[0] - pad, hi[0] + pad); ax.set_ylim(lo[1] - pad, hi[1] + pad); ax.set_aspect("equal")
        style(ax, ttl + (" (clipped to GT extent)" if key == "map" else ""), "y, m", "x, m")
    axes["map"].legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3, frameon=False, fontsize=9)

    # --- errors
    ok_runs = [r for r in runs if not r["diverged"]]
    for r in ok_runs:
        q = rv.interp_pos(r["t"], r["p"], gt_t, 0.5)
        e = q - gt_p
        r["err"] = (gt_t, e)
        axes["err"].plot(T(gt_t), np.linalg.norm(e, axis=1), color=r["c"], lw=1.3, label=r["label"])
        axes["err_hv"].plot(T(gt_t), np.linalg.norm(e[:, :2], axis=1), color=r["c"], lw=1.2)
        axes["err_hv"].plot(T(gt_t), e[:, 2], color=r["c"], lw=0.9, ls="--")
    style(axes["err"], "Position error |p - p_GT|", "m"); vi_init_lines(axes["err"], runs, t0)
    style(axes["err_hv"], "Horizontal error (solid) and vertical error z - z_GT (dashed)", "m")
    top = np.nanpercentile(np.concatenate([np.linalg.norm(r["err"][1], axis=1) for r in ok_runs] or [np.ones(1)]), 98)
    axes["err"].set_ylim(0, max(1, top * 1.1)); axes["err_hv"].set_ylim(-max(1, top * 0.5), max(1, top * 1.1))

    # --- speed / heading
    ax = axes["speed"]
    ax.plot(T(tg), spd_gt, color=GT_C, lw=2, label="GT")
    for r in runs:
        if r["kin"]:
            ax.plot(T(r["kin"]["t"]), r["kin"]["spd"], color=r["c"], lw=1.1)
        if "vel" in r and not r["diverged"]:
            tv, v = r["vel"]
            ax.plot(T(tv), np.linalg.norm(v[:, :2], axis=1), color=r["c"], lw=0.9, ls="--", alpha=0.8)
    style(ax, "Horizontal speed: GT, from each trajectory (solid), filter velocity state (dashed)", "m/s")
    ax.set_ylim(0, max(1.2, np.nanpercentile(spd_gt, 99) * 2))
    ax = axes["heading"]
    for r in runs:
        if r["kin"]:
            hg = np.interp(r["kin"]["t"], gk["t"], np.unwrap(gk["head"]))
            mv = np.interp(r["kin"]["t"], gk["t"], gk["spd"]) > MIN_SPEED
            ax.plot(T(r["kin"]["t"][mv]), np.rad2deg(wrap(r["kin"]["head"][mv] - hg[mv])), ".", color=r["c"], ms=1.5)
    style(ax, "Course error: direction of travel minus GT direction (moving only)", "deg"); ax.set_ylim(-60, 60)

    # --- attitude vs VN-100
    if have_vn:
        for r in ok_runs:
            Rv = interp_R(t_v, R_v, r["t"])
            ok = np.isfinite(Rv[:, 0, 0])
            er = np.stack(rpy(r["R_wB"][ok]), 1); ev = np.stack(rpy(Rv[ok]), 1)
            axes["rollpitch"].plot(T(r["t"][ok]), np.rad2deg(er[:, 0]), color=r["c"], lw=0.9)
            axes["rollpitch"].plot(T(r["t"][ok]), np.rad2deg(er[:, 1]), color=r["c"], lw=0.9, ls="--")
            dy = wrap(er[:, 2] - ev[:, 2]); dy = wrap(dy - np.angle(np.exp(1j * dy).mean()))
            axes["yaw"].plot(T(r["t"][ok]), np.rad2deg(dy), color=r["c"], lw=1.0)
        axes["rollpitch"].plot(T(t_v), np.rad2deg(rpy_v[:, 0]), color=GT_C, lw=0.6, alpha=0.6)
        axes["rollpitch"].plot(T(t_v), np.rad2deg(rpy_v[:, 1]), color=GT_C, lw=0.6, alpha=0.6, ls="--")
        style(axes["rollpitch"], "Roll (solid) / pitch nose-up (dashed): runs vs VN-100 AHRS (black)", "deg")
        axes["rollpitch"].set_ylim(-25, 25)
        style(axes["yaw"], "Yaw minus VN-100 yaw, constant offset removed (yaw drift)", "deg"); axes["yaw"].set_ylim(-45, 45)

    # --- accelerations
    for key, gt_a, imu_col, ttl in (("acc_t", at_gt, 0, "Tangential acceleration (low-pass %.1f Hz)" % FC),
                                     ("acc_r", ar_gt, 1, "Radial (centripetal) acceleration, left turn +")):
        ax = axes[key]
        if have_vn:
            ax.plot(T(t_i), lin_i[:, imu_col], color="#b0b0b0", lw=0.6, label="T265 accelerometer - g (VN tilt)")
        for r in runs:
            if r["kin"]:
                ax.plot(T(r["kin"]["t"]), r["kin"]["at" if key == "acc_t" else "ar"], color=r["c"], lw=0.7, alpha=0.7)
        ax.plot(T(tg), gt_a, color=GT_C, lw=1.6, label="GT", zorder=5)
        style(ax, ttl + ": GT, IMU, each trajectory", "m/s²"); ax.set_ylim(-1.2, 1.2)
        ax.legend(fontsize=8, loc="upper right", frameon=False)

    # --- raw IMU
    ax = axes["imu"]
    ax.plot(T(t_i), lowpass(t_i, np.linalg.norm(acc_i, axis=1) - G, 1.0), color="#c0392b", lw=0.7, label="|a| - g (1 Hz)")
    ax2 = ax.twinx(); ax2.plot(T(t_i), np.rad2deg(lowpass(t_i, np.linalg.norm(gyr_i, axis=1), 1.0)), color="#7f8c8d", lw=0.7)
    ax2.set_ylabel("|ω|, deg/s", color="#7f8c8d"); ax.set_ylim(-1, 1)
    vi_init_lines(ax, runs, t0)
    style(ax, "Raw T265 IMU, low-pass 1 Hz: |a| - g (red), |ω| (grey); dotted = VI init", "m/s²")

    # --- biases / scale / keyframes
    for key, lab, unit in (("bias_a", "Accelerometer bias states (x solid, y dashed, z dotted)", "m/s²"),
                           ("bias_g", "Gyro bias states (x solid, y dashed, z dotted)", "rad/s")):
        if key not in axes:
            continue
        for r in runs:
            if key in r:
                tb, b = r[key]
                for k, ls in enumerate(("-", "--", ":")):
                    axes[key].plot(T(tb), b[:, k], color=r["c"], lw=1.0, ls=ls)
        style(axes[key], lab, unit)
    if "scale" in axes:
        ax = axes["scale"]
        for r in runs:
            if "scale" in r:
                ts, s, name = r["scale"]
                ax.plot(T(ts), s, color=r["c"], lw=1.1, label=f"{r['label']}: {name}")
            if "depth_scale" in r:
                tcam, ds = r["depth_scale"]
                ax.plot(T(tcam), ds, ".", color=r["c"], ms=1, alpha=0.4, label=f"{r['label']}: D435i / MASt3R depth")
        style(ax, "Scale signals", "-"); ax.set_yscale("log"); ax.legend(fontsize=7.5, frameon=False, loc="best")
    if "nkf" in axes:
        for r in runs:
            if "nkf" in r:
                tk, n = r["nkf"]
                axes["nkf"].plot(T(tk), n, color=r["c"], lw=1.2)
        style(axes["nkf"], "Keyframes so far", "count")
    if "rpe" in axes:
        ax = axes["rpe"]
        w = 0.8 / max(1, sum("metrics" in r for r in runs)); j = 0
        for r in runs:
            seg = (r.get("metrics") or {}).get("rpe_segments") or {}
            if not seg:
                continue
            L = sorted(seg, key=lambda x: float(x))
            vals = [seg[x]["trans_m"]["rmse"] if isinstance(seg[x], dict) and "trans_m" in seg[x] else np.nan for x in L]
            ax.bar(np.arange(len(L)) + j * w, vals, w, color=r["c"]); j += 1
            ax.set_xticks(np.arange(len(L)) + 0.4 - w / 2); ax.set_xticklabels([f"{float(x):g} m" for x in L])
        style(ax, "RPE translation RMSE per segment length", "m", "segment length")

    for k, ax in axes.items():
        if k not in ("map", "map60", "rpe"):
            ax.set_xlim(0, tmax)
    fig.suptitle(a.title or f"ROVER {seq}: VIO diagnostics", x=0.05, ha="left", fontsize=14, fontweight="bold")
    out = Path(a.out or ROOT / "results/diag" / f"{seq}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
    print("wrote", out)


if __name__ == "__main__":
    main()
