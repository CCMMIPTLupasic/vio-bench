#!/usr/bin/env python
"""How much does IMU orientation tell us on a ground robot?  Orientation analysis on ROVER.

ROVER GT is the prism position only (total station, ~2 Hz), so there is no orientation GT. References are built
from the position, over windows of +-HALF GT samples (~+-1 s, ~0.8 m of travel):
  * yaw   ~ GT heading = direction of the horizontal velocity (the wheeled robot drives where it points; checked
            on DBA-Fusion's own trajectory: velocity is along body +x, median |heading - yaw| 3-5 deg). Used only
            on straight segments (|gyro z| < 0.05 rad/s), where the prism lever arm does not bend the path.
  * pitch ~ GT path slope = atan(dz / ds) along the travel direction (terrain slope, not suspension pitch).
  * roll  -- no reference: sources are compared with each other only.
  * yaw drift: change of yaw over ~60 s vs change of GT heading (offset-free, straight-segment pairs).
Sources are averaged over the same windows, then constant offsets (mount, magnetic declination, arbitrary world
yaw) are removed per source (median / circular mean): only noise and drift are counted.

Sources, all for the robot body B = prism / VN-100 frame (x forward, y left, z up; world z up):
  dbafusion  DBA-Fusion trajectory (T265 IMU pose)                                       R_wB = R_w,imu R_imu,prism
  openvins   OpenVINS mono trajectory (T265 IMU pose)
  orbslam3   ORB-SLAM3 mono-inertial, median-APE run (T265 IMU pose)
             VIO worlds are re-levelled so that the mean specific force R_wB a_B over the sequence points to +z
             (OpenVINS / DBA-Fusion: ~0.1-0.9 deg, a sanity check; ORB-SLAM3's world is its first keyframe's body
             frame: ~90 deg).
  vn100      VectorNav VN-100 on-board AHRS (Kalman filter: gyro + accel + magnetometer), yaw/pitch/roll columns
  t265_cf    our complementary (Mahony) filter on the raw T265 IMU, no magnetometer -> yaw = integrated gyro;
             accelerometer correction time constant tau = 3 s (t265_cf), 30 s (t265_cf30) and none (t265_gyro)
  flat       roll = pitch = 0 (baseline: "the ground is flat")

NB: the ROVER GT xy axes are left-handed w.r.t. z-up (survey-style, e.g. North/East/Up): GT heading rate is
anti-correlated with the gyro yaw rate, and SE(3) Umeyama aligns every estimate upside down (R_zz ~ -1) instead.
load_gt() therefore mirrors y. (For APE on these nearly planar paths the effect is < 0.02 m, see README.)

Also: per-axis accelerometer signals (T265 and VN-100 in B), their spread while driving, and the tilt noise
that an accelerometer-only attitude would have (atan(sigma_xy / g)).

usage: pixi run orientation [--seqs park_2023-07-31 ...]  -> results/orientation/rover/<seq>/*.png, metrics.json
needs: data/rover/<seq>/aux/vn100_imu.txt  (python3 tools/rover/fetch_subset.py aux <seq>)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.spatial.transform import Rotation as Rot, Slerp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEQS = ["garden_small_2024-05-29_1", "campus_small_2024-02-19", "park_2023-07-31"]
G = 9.81
HALF = 2            # GT samples on each side of a reference window
MIN_SPEED = 0.15    # m/s
STRAIGHT = 0.05     # rad/s, |mean gyro z| below this = not turning
DRIFT_DT = 60.0     # s, yaw drift horizon
R_ENU_NED = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]])
COLORS = {"openvins": "tab:blue", "orbslam3": "tab:orange", "dbafusion": "tab:green", "vn100": "tab:purple",
          "t265_cf": "tab:red", "t265_cf30": "tab:pink", "t265_gyro": "tab:brown", "flat": "0.5"}
LABELS = {"openvins": "OpenVINS (VIO)", "orbslam3": "ORB-SLAM3 (VIO)", "dbafusion": "DBA-Fusion (VIO)",
          "vn100": "VN-100 AHRS (gyro+acc+mag)", "t265_cf": "T265 IMU, gyro+acc filter (tau 3 s)",
          "t265_cf30": "T265 IMU, gyro+acc filter (tau 30 s)", "t265_gyro": "T265 IMU, gyro only", "flat": "flat ground (0)"}
VIO = ["openvins", "orbslam3", "dbafusion"]
SOURCES = VIO + ["vn100", "t265_cf", "t265_cf30", "t265_gyro"]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rpy(R):
    """ZYX Euler of body-to-world rotations (FLU body, z-up world): roll, pitch (nose UP positive), yaw [rad]."""
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    pitch_up = np.arcsin(np.clip(R[:, 2, 0], -1, 1))  # = -pitch about y (y points left)
    roll = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    return roll, pitch_up, yaw


# ---------------------------------------------------------------- loading
def load_calib():
    c = yaml.safe_load(open(ROOT / "data/rover/calib_t265.yaml"))
    return np.array(c["prism"]["T_imu_prism"])[:3, :3]  # p_imu = R p_prism  (prism axes == VN-100 axes)


def load_gt(seq):
    d = np.loadtxt(ROOT / "data/rover" / seq / "gt_tum.txt")
    return d[:, 0], d[:, 1:4] * [1, -1, 1]  # left-handed survey xy -> right-handed (see module docstring)


def vio_path(seq, m):
    if m == "orbslam3":
        d = ROOT / "results/orbslam3_mono_inertial/rover" / seq
        runs = ROOT / "results/summary/rover" / seq / "orbslam3_runs.json"
        return d / (json.loads(runs.read_text())["orbslam3_mono_inertial"]["used"] if runs.exists() else "traj_tum.txt")
    return ROOT / {"openvins": f"results/openvins/rover/{seq}/rover_t265_mono/traj_tum.txt",
                   "dbafusion": f"results/dbafusion/rover/{seq}/traj_tum.txt"}[m]


def load_vio(seq, m, R_imu_B, imu):
    """IMU pose trajectory -> (t, R_wB), world re-levelled with the mean specific force (see module docstring)."""
    d = np.loadtxt(vio_path(seq, m))
    d = d[np.concatenate([[True], np.diff(d[:, 0]) > 0])]
    R = Rot.from_quat(d[:, 4:8]).as_matrix() @ R_imu_B
    t_i, acc_i = imu
    a = np.stack([np.interp(d[:, 0], t_i, acc_i[:, k]) for k in range(3)], 1)
    g = np.einsum("nij,nj->i", R, a); g /= np.linalg.norm(g)
    lev = Rot.align_vectors([[0, 0, 1.0]], [g])[0].as_matrix()
    return d[:, 0], lev @ R, float(np.rad2deg(np.arccos(np.clip(g[2], -1, 1))))


def load_vn100(seq):
    """vn100/imu.txt: t_start t_end acc(3) gyro(3) mag(3) yaw pitch roll [deg] (VN NED/FRD Euler convention).
    The published acc/gyro columns are in B (VN100-To-Prism = identity, acc_z = +g at rest). Mapping the YPR
    attitude through NED->ENU gives roll/pitch that agree with the accelerometer tilt at rest (checked on all 3 seqs)."""
    d = np.loadtxt(ROOT / "data/rover" / seq / "aux/vn100_imu.txt")
    R_wB = R_ENU_NED @ Rot.from_euler("ZYX", np.deg2rad(d[:, 11:14])).as_matrix()
    return d[:, 1], R_wB, d[:, 2:5], d[:, 5:8]


def load_t265_imu(seq, R_imu_B):
    d = np.loadtxt(ROOT / "data/rover" / seq / "asl/mav0/imu0/data.csv", delimiter=",", comments="#")
    R_B_imu = R_imu_B.T
    return d[:, 0] * 1e-9, d[:, 4:7] @ R_B_imu.T, d[:, 1:4] @ R_B_imu.T  # t, acc, gyro in B


# ---------------------------------------------------------------- filter / helpers
def mahony(t, acc, gyro, still_s=5.0, tau=3.0):
    """Attitude from gyro + accelerometer only (no magnetometer). Gyro bias from the first still_s seconds
    (ROVER starts standing). tau = time constant with which the accelerometer pulls roll/pitch back to gravity."""
    bias = gyro[t < t[0] + still_s].mean(0)
    z = acc[t < t[0] + still_s].mean(0); z /= np.linalg.norm(z)
    x = np.cross([0, 1.0, 0], z); x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])  # initial R_wB from gravity, yaw = 0
    out = np.empty((len(t), 3, 3)); kp = 1.0 / tau
    for i in range(len(t)):
        dt = 0.0 if i == 0 else t[i] - t[i - 1]
        w = gyro[i] - bias
        n = np.linalg.norm(acc[i])
        if 0.7 * G < n < 1.3 * G:  # use gravity only when not strongly accelerating
            w = w + kp * np.cross(acc[i] / n, R[2])  # R[2] = world up expressed in B
        R = R @ Rot.from_rotvec(w * dt).as_matrix()
        out[i] = R
    return out


def interp_R(t_src, R_src, t_q):
    u = np.concatenate([[True], np.diff(t_src) > 0])  # drop duplicated / non-increasing stamps
    t_src, R_src = t_src[u], R_src[u]
    out = np.full((len(t_q), 3, 3), np.nan)
    m = (t_q >= t_src[0]) & (t_q <= t_src[-1])
    if m.any():
        out[m] = Slerp(t_src, Rot.from_matrix(R_src))(t_q[m]).as_matrix()
    return out


def windows(t_gt, p_gt, tg, gz):
    """Reference windows [i-HALF, i+HALF] of GT samples: centre time, heading, slope, straight flag, grid slices."""
    i = np.arange(HALF, len(t_gt) - HALF)
    dp = p_gt[i + HALF] - p_gt[i - HALF]
    dt = t_gt[i + HALF] - t_gt[i - HALF]
    ds = np.linalg.norm(dp[:, :2], axis=1)
    ok = (ds / dt > MIN_SPEED) & (dt < 4.0)
    i, dp, ds = i[ok], dp[ok], ds[ok]
    a = np.searchsorted(tg, t_gt[i - HALF]); b = np.searchsorted(tg, t_gt[i + HALF])
    straight = np.array([abs(gz[x:y].mean()) < STRAIGHT if y > x else False for x, y in zip(a, b)])
    return dict(t=t_gt[i], yaw=np.arctan2(dp[:, 1], dp[:, 0]), slope=np.arctan2(dp[:, 2], ds),
                straight=straight, a=a, b=b)


def win_mean(E, W):
    """Window means of roll/pitch (arithmetic) and yaw (circular) of a (N,3) grid series."""
    out = np.full((len(W["t"]), 3), np.nan)
    for k, (x, y) in enumerate(zip(W["a"], W["b"])):
        s = E[x:y]
        if y > x and np.isfinite(s).all():
            out[k, :2] = s[:, :2].mean(0)
            out[k, 2] = np.angle(np.exp(1j * s[:, 2]).mean())
    return out


def stats(r):
    r = r[np.isfinite(r)]
    return dict(rmse_deg=float(np.rad2deg(np.sqrt(np.mean(r ** 2)))),
                p95_deg=float(np.rad2deg(np.percentile(np.abs(r), 95))), n=int(len(r)))


# ---------------------------------------------------------------- per sequence
def analyse(seq, out, skip_dbaf_s=0.0):
    R_imu_B = load_calib()
    t_gt, p_gt = load_gt(seq)
    t0 = t_gt[0]
    t_v, R_v, acc_v, gyr_v = load_vn100(seq)
    t_i, acc_i, gyr_i = load_t265_imu(seq, R_imu_B)
    src, levels = {}, {}
    for m in VIO:
        if vio_path(seq, m).exists():
            t_m, R_m, levels[m] = load_vio(seq, m, R_imu_B, (t_i, acc_i))
            src[m] = (t_m, R_m)
    src.update({"vn100": (t_v, R_v), "t265_cf": (t_i, mahony(t_i, acc_i, gyr_i, tau=3.0)),
                "t265_cf30": (t_i, mahony(t_i, acc_i, gyr_i, tau=30.0)), "t265_gyro": (t_i, mahony(t_i, acc_i, gyr_i, tau=1e9))})

    tg = np.arange(max(t_gt[0], t_v[0], t_i[0]), min(t_gt[-1], t_v[-1], t_i[-1]), 0.1)  # 10 Hz grid
    E = {k: np.stack(rpy(interp_R(ts, Rs, tg)), 1) for k, (ts, Rs) in src.items()}  # (N,3) roll, pitch_up, yaw
    if skip_dbaf_s:
        E["dbafusion"][tg < t0 + skip_dbaf_s] = np.nan
    gz = np.interp(tg, t_i, gyr_i[:, 2])
    W = windows(t_gt, p_gt, tg, gz)

    met = {"seq": seq, "duration_s": float(t_gt[-1] - t0), "n_windows": int(len(W["t"])),
           "n_straight": int(W["straight"].sum()), "dbafusion_skipped_s": skip_dbaf_s,
           "vio_relevel_deg": levels, "sources": {}}
    res = {}
    for k in [s for s in SOURCES if s in src] + ["flat"]:
        A = np.zeros((len(W["t"]), 3)) if k == "flat" else win_mean(E[k], W)
        ep = A[:, 1] - W["slope"]
        off_p = np.nanmedian(ep); rp = ep - off_p
        s = {"pitch_vs_slope": dict(stats(rp), offset_deg=float(np.rad2deg(off_p)))}
        ry = np.full(len(W["t"]), np.nan)
        if k != "flat":
            ey = np.where(W["straight"], wrap(A[:, 2] - W["yaw"]), np.nan)
            off_y = np.angle(np.nanmean(np.exp(1j * ey)))
            ry = wrap(ey - off_y)
            s["yaw_vs_heading"] = dict(stats(ry), offset_deg=float(np.rad2deg(off_y)))
            # drift: yaw change over ~DRIFT_DT vs heading change, straight windows only
            idx = np.flatnonzero(W["straight"] & np.isfinite(A[:, 2]))
            tt = W["t"][idx]; j = np.searchsorted(tt, tt + DRIFT_DT)
            v = j < len(idx)
            p, q = idx[v], idx[j[v]]
            good = np.abs(W["t"][q] - W["t"][p] - DRIFT_DT) < 10
            dd = wrap((A[q, 2] - A[p, 2]) - (W["yaw"][q] - W["yaw"][p]))[good]
            s[f"yaw_drift_{int(DRIFT_DT)}s"] = stats(dd)
        met["sources"][k] = s
        res[k] = (A, rp, ry)

    # roll/pitch agreement between sources (10 Hz grid, offsets removed) -- the only roll check available
    met["tilt_diff_rms_deg"] = {}
    for a in [k for k in src if k != "vn100"]:
        ok = np.isfinite(E[a][:, :2]).all(1) & np.isfinite(E["vn100"][:, :2]).all(1)
        for j, nm in [(0, "roll"), (1, "pitch")]:
            d = E[a][ok, j] - E["vn100"][ok, j]
            met["tilt_diff_rms_deg"][f"{a}-vn100/{nm}"] = float(np.rad2deg(np.sqrt(np.mean((d - np.median(d)) ** 2))))
    ok = np.isfinite(E["vn100"][:, :2]).all(1)
    # how "free" roll/pitch are at all: spread of the VN-100 tilt over the sequence
    met["tilt_spread_vn100_deg"] = {nm: dict(std=float(np.rad2deg(np.std(E["vn100"][ok, j]))),
                                             p5_p95=float(np.rad2deg(np.ptp(np.percentile(E["vn100"][ok, j], [5, 95])))))
                                    for j, nm in [(0, "roll"), (1, "pitch")]}
    met["gt_slope_spread_deg"] = dict(std=float(np.rad2deg(np.std(W["slope"]))),
                                      p5_p95=float(np.rad2deg(np.ptp(np.percentile(W["slope"], [5, 95])))))

    # accelerometer: spread per axis standing vs driving, and the tilt noise of an accelerometer-only attitude
    speed = np.linalg.norm(p_gt[2:, :2] - p_gt[:-2, :2], axis=1) / (t_gt[2:] - t_gt[:-2])
    met["accel"] = {}
    for nm, (ta, aa) in {"t265": (t_i, acc_i), "vn100": (t_v, acc_v)}.items():
        sp = np.interp(ta, t_gt[1:-1], speed)
        d = {"rate_hz": float(1.0 / np.median(np.diff(ta)))}
        for lab, mk in [("still", sp < 0.02), ("moving", sp > MIN_SPEED)]:
            if mk.sum() > 50:
                sd = aa[mk].std(0)
                d[lab] = dict(std_xyz=[round(float(x), 3) for x in sd],
                              tilt_noise_deg=float(np.rad2deg(np.arctan(np.hypot(sd[0], sd[1]) / G))))
        met["accel"][nm] = d

    plots(seq, out, tg - t0, E, W, res, met, t0, (t_i, acc_i), (t_v, acc_v))
    (out / "metrics.json").write_text(json.dumps(met, indent=1))
    return met


def plots(seq, out, tgr, E, W, res, met, t0, imu_t265, imu_vn):
    out.mkdir(parents=True, exist_ok=True)
    name = seq.split("_")[0]
    tw = W["t"] - t0
    S = met["sources"]

    fig, ax = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    for k in [k for k in ["vn100", "t265_cf"] + VIO if k in E]:
        ax[0].plot(tgr, np.rad2deg(E[k][:, 0] - np.nanmedian(E[k][:, 0])), color=COLORS[k], lw=.7, label=LABELS[k])
        ax[1].plot(tgr, np.rad2deg(E[k][:, 1]) - S[k]["pitch_vs_slope"]["offset_deg"], color=COLORS[k], lw=.7)
        ax[2].plot(tgr, np.rad2deg(wrap(E[k][:, 2] - np.deg2rad(S[k]["yaw_vs_heading"]["offset_deg"]))),
                   color=COLORS[k], lw=.7)
    ax[1].plot(tw, np.rad2deg(W["slope"]), ".", ms=2.5, color="k", label="GT slope atan(dz/ds)")
    st = W["straight"]
    ax[2].plot(tw[st], np.rad2deg(W["yaw"][st]), ".", ms=2.5, color="k", label="GT heading (straight segments)")
    for a, l in zip(ax, ["roll − median, deg", "pitch (nose up), deg", "yaw, deg"]):
        a.set_ylabel(l); a.grid(alpha=.3)
    ax[0].set_title(f"{name}: orientation of the robot body (constant offsets removed per source)")
    ax[0].legend(fontsize=7, ncol=3, loc="upper right"); ax[1].legend(fontsize=7, loc="upper right")
    ax[2].legend(fontsize=7, loc="lower right")
    ax[-1].set_xlabel("t, s"); fig.tight_layout(); fig.savefig(out / "orientation.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    for k in [k for k in ["flat"] + SOURCES if k in res]:
        _, rp, ry = res[k]
        ax[0].plot(tw, np.rad2deg(rp), color=COLORS[k], lw=.8,
                   label=f"{LABELS[k]}: RMSE {S[k]['pitch_vs_slope']['rmse_deg']:.2f}°")
        if k != "flat":
            m = np.isfinite(ry)
            ax[1].plot(tw[m], np.rad2deg(ry[m]), ".-", ms=2, color=COLORS[k], lw=.5,
                       label=f"{LABELS[k]}: RMSE {S[k]['yaw_vs_heading']['rmse_deg']:.1f}°, "
                             f"drift/{int(DRIFT_DT)} s {S[k][f'yaw_drift_{int(DRIFT_DT)}s']['rmse_deg']:.1f}°")
    ax[0].set_ylabel("pitch − GT slope, deg"); ax[1].set_ylabel("yaw − GT heading, deg")
    for a in ax:
        a.grid(alpha=.3); a.legend(fontsize=7, loc="upper left")
    ax[0].set_title(f"{name}: error vs GT-derived references (windows of ±{HALF} GT samples, moving > {MIN_SPEED} m/s)")
    ax[1].set_xlabel("t, s"); fig.tight_layout(); fig.savefig(out / "orientation_error.png", dpi=130); plt.close(fig)

    (t_i, acc_i), (t_v, acc_v) = imu_t265, imu_vn
    fig, ax = plt.subplots(3, 2, figsize=(11, 6.5), sharex="col", gridspec_kw=dict(width_ratios=[2, 1]))
    w0 = W["t"][len(W["t"]) // 2]; win = (w0, w0 + 10)
    for j, axn in enumerate("xyz"):
        for tt, aa, col, lab in [(t_i, acc_i, "tab:red", "T265 (BMI055), 200 Hz"),
                                 (t_v, acc_v, "tab:purple", "VN-100, ~66 Hz")]:
            ax[j, 0].plot(tt - t0, aa[:, j], color=col, lw=.3, alpha=.8, label=lab)
            m = (tt > win[0]) & (tt < win[1])
            ax[j, 1].plot(tt[m] - t0, aa[m, j], color=col, lw=.6)
        ax[j, 0].set_ylabel(f"a_{axn}, m/s²")
        for a in ax[j]:
            a.grid(alpha=.3)
    ax[0, 0].legend(fontsize=7, loc="upper right")
    ax[0, 0].set_title(f"{name}: accelerometer in the robot frame (x fwd, y left, z up)")
    ax[0, 1].set_title("zoom: 10 s of driving")
    ax[2, 0].set_xlabel("t, s"); ax[2, 1].set_xlabel("t, s")
    fig.tight_layout(); fig.savefig(out / "accel_axes.png", dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=SEQS)
    ap.add_argument("--skip-dbaf-park", type=float, default=60.0,
                    help="ignore the first N s of DBA-Fusion on park (start-up failure, see README)")
    a = ap.parse_args()
    allm = {}
    for s in a.seqs:
        m = analyse(s, ROOT / "results/orientation/rover" / s, a.skip_dbaf_park if s.startswith("park") else 0.0)
        allm[s] = m
        print(f"\n== {s}  windows {m['n_windows']}, straight {m['n_straight']}")
        for k, v in m["sources"].items():
            print(f"  {k:10s} " + "  ".join(f"{q}: {x['rmse_deg']:.2f}° (p95 {x['p95_deg']:.1f}, n {x['n']})"
                                          for q, x in v.items()))
        print("  tilt diff rms:", {k: round(v, 2) for k, v in m["tilt_diff_rms_deg"].items()})
        print("  tilt spread vn100:", json.dumps(m["tilt_spread_vn100_deg"]), " gt slope:", json.dumps(m["gt_slope_spread_deg"]))
        print("  accel:", json.dumps(m["accel"]))
    (ROOT / "results/orientation/rover/summary.json").write_text(json.dumps(allm, indent=1))


if __name__ == "__main__":
    main()
