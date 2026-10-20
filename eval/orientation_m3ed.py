#!/usr/bin/env python
"""Orientation errors against a full 6DoF GT (M3ED; any sequence converted by tools/m3ed/m3ed_to_asl.py).

Question (same as eval/orientation_rover.py, now with real orientation GT): how good is the attitude that a VIO or
the IMU alone gives on a ground vehicle, and how much do roll/pitch move at all?

Frame-independent definitions (body = IMU frame, the same for GT and the VIO trajectories):
  * every world (GT and each estimate) is re-levelled so that the mean specific force R_wB a_B points to +z;
  * tilt error  = angle between the estimated and the GT "up" direction expressed in the body frame
                  (= the roll/pitch error, independent of how the IMU is mounted);
  * heading error = difference of the yaw of the body x axis projected on the horizontal plane, after removing the
                  constant offset (estimated worlds have an arbitrary yaw);
  * yaw drift over DT seconds = change of heading error between t and t+DT.
Sources: the given estimates, an IMU-only complementary (Mahony) filter on the raw IMU (gyro bias = mean over the
first 2 s only if the GT shows the vehicle standing, else 0), and "constant tilt" (the median GT up-vector in the body
frame: what a flat-ground assumption gives once the mounting is calibrated).

usage: python eval/orientation_m3ed.py --seq-dir data/m3ed/SEQ --est dbafusion=traj.txt [...] --out DIR
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation as Rot, Slerp  # noqa: E402

G = 9.81
COL = {"dbafusion": "tab:green", "openvins": "tab:blue", "orbslam3": "tab:orange", "imu_cf": "tab:red",
       "const_tilt": "0.5"}


def load_tum(p):
    d = np.loadtxt(p)
    d = d[np.concatenate([[True], np.diff(d[:, 0]) > 0])]
    return d[:, 0], d[:, 1:4], Rot.from_quat(d[:, 4:8]).as_matrix()


def load_imu(seq_dir):
    d = np.loadtxt(f"{seq_dir}/asl/mav0/imu0/data.csv", delimiter=",", comments="#")
    return d[:, 0] * 1e-9, d[:, 1:4], d[:, 4:7]   # t, gyro, acc


def interp_R(t, R, tq):
    out = np.full((len(tq), 3, 3), np.nan)
    m = (tq >= t[0]) & (tq <= t[-1])
    out[m] = Slerp(t, Rot.from_matrix(R))(tq[m]).as_matrix()
    return out


def level(t, R, ti, acc):
    a = np.stack([np.interp(t, ti, acc[:, k]) for k in range(3)], 1)
    g = np.einsum("nij,nj->i", R, a); g /= np.linalg.norm(g)
    L = Rot.align_vectors([[0, 0, 1.0]], [g])[0].as_matrix()
    return L @ R, float(np.degrees(np.arccos(np.clip(g[2], -1, 1))))


def mahony(t, acc, gyro, bias, tau=3.0):
    z = acc[t < t[0] + 1.0].mean(0); z /= np.linalg.norm(z)
    x = np.cross([0, 1.0, 0], z); x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z]); out = np.empty((len(t), 3, 3)); kp = 1.0 / tau
    for i in range(len(t)):
        dt = 0.0 if i == 0 else t[i] - t[i - 1]
        w = gyro[i] - bias; n = np.linalg.norm(acc[i])
        if 0.7 * G < n < 1.3 * G:
            w = w + kp * np.cross(acc[i] / n, R[2])
        R = R @ Rot.from_rotvec(w * dt).as_matrix(); out[i] = R
    return out


def up_body(R):          # world +z expressed in the body frame
    return R[:, 2, :]


def heading(R):          # yaw of the body axis that is most horizontal on average (x unless x is ~vertical)
    return np.arctan2(R[:, 1, 0], R[:, 0, 0])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def stats(e):
    e = np.abs(e[np.isfinite(e)])
    return dict(rmse_deg=float(np.degrees(np.sqrt(np.mean(e ** 2)))), p95_deg=float(np.degrees(np.percentile(e, 95))),
                max_deg=float(np.degrees(e.max())), n=int(len(e))) if len(e) else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-dir", required=True)
    ap.add_argument("--est", nargs="*", default=[], metavar="LABEL=TUM")
    ap.add_argument("--out", required=True)
    ap.add_argument("--drift-dt", type=float, default=30.0)
    ap.add_argument("--tau", type=float, nargs="+", default=[3.0, 30.0],
                    help="time constants [s] of the accelerometer correction of the IMU-only filter (one source each)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seq = os.path.basename(a.seq_dir.rstrip("/"))
    ti, gyr, acc = load_imu(a.seq_dir)
    tg, pg, Rg = load_tum(f"{a.seq_dir}/gt_tum.txt")
    Rg, gt_lev = level(tg, Rg, ti, acc)
    grid = np.arange(max(tg[0], ti[0]), min(tg[-1], ti[-1]), 0.05)
    RG = interp_R(tg, Rg, grid)
    speed = np.interp(grid, tg[1:], np.linalg.norm(np.diff(pg, axis=0), axis=1) / np.diff(tg))
    still = speed[grid < grid[0] + 2.0].max() < 0.05
    bias = gyr[ti < ti[0] + 2.0].mean(0) if still else np.zeros(3)
    src = {f"imu_cf_tau{tau:g}s": (ti, mahony(ti, acc, gyr, bias, tau=tau)) for tau in a.tau}
    lev = {}
    for e in a.est:
        lab, p = e.split("=", 1)
        t, _, R = load_tum(p)
        R, lev[lab] = level(t, R, ti, acc)
        src[lab] = (t, R)
    upG, hG = up_body(RG), heading(RG)
    med = np.median(upG, 0); med /= np.linalg.norm(med)
    met = {"seq": seq, "duration_s": float(grid[-1] - grid[0]), "gt_relevel_deg": gt_lev, "est_relevel_deg": lev,
           "gyro_bias_from_still_start": bool(still), "sources": {},
           "gt_tilt_vs_median_deg": stats(np.arccos(np.clip(upG @ med, -1, 1)))}
    err = {}
    met["sources"]["const_tilt"] = {"tilt": stats(np.arccos(np.clip(upG @ med, -1, 1)))}
    err["const_tilt"] = (np.degrees(np.arccos(np.clip(upG @ med, -1, 1))), None)
    for lab, (t, R) in src.items():
        RE = interp_R(t, R, grid)
        ok = np.isfinite(RE[:, 0, 0])
        tilt = np.full(len(grid), np.nan); hd = np.full(len(grid), np.nan)
        tilt[ok] = np.arccos(np.clip(np.einsum("ij,ij->i", up_body(RE[ok]), upG[ok]), -1, 1))
        d = wrap(heading(RE[ok]) - hG[ok]); off = np.angle(np.mean(np.exp(1j * d)))
        hd[ok] = wrap(d - off)
        k = int(round(a.drift_dt / 0.05))
        drift = wrap(hd[k:] - hd[:-k]) if len(hd) > k else np.array([])
        met["sources"][lab] = {"tilt": stats(tilt), "heading": stats(hd), f"heading_drift_{int(a.drift_dt)}s": stats(drift),
                               "heading_offset_deg": float(np.degrees(off))}
        err[lab] = (np.degrees(tilt), np.degrees(hd))
    # accelerometer: spread per axis standing / moving and accel-only tilt noise
    sp_i = np.interp(ti, grid, speed)
    met["accel"] = {}
    for lab_, m in [("still", sp_i < 0.05), ("moving", sp_i > 1.0)]:
        if m.sum() > 100:
            sd = acc[m].std(0)
            met["accel"][lab_] = {"std_xyz": [float(x) for x in sd], "n": int(m.sum())}
    json.dump(met, open(f"{a.out}/metrics.json", "w"), indent=1)

    tr = grid - grid[0]
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for lab, (te, he) in err.items():
        c = COL.get(lab, None) if not lab.startswith("imu_cf") else ("tab:red" if lab.endswith("tau3s") else "tab:purple")
        ax[0].plot(tr, te, lw=.8, color=c, label=f"{lab}: RMSE {met['sources'][lab]['tilt'].get('rmse_deg', np.nan):.2f}°")
        if he is not None:
            ax[1].plot(tr, he, lw=.8, color=c, label=f"{lab}: RMSE {met['sources'][lab]['heading'].get('rmse_deg', np.nan):.2f}°")
    ax[0].set_ylabel("tilt error (roll/pitch), deg"); ax[1].set_ylabel("heading error, deg"); ax[1].set_xlabel("t, s")
    for x in ax:
        x.grid(alpha=.3); x.legend(fontsize=7)
    ax[0].set_title(f"{seq}: attitude error vs 6DoF GT (const_tilt = flat ground with calibrated mounting)")
    fig.tight_layout(); fig.savefig(f"{a.out}/orientation_error.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
    tt = ti - grid[0]
    for j, n in enumerate("xyz"):
        ax[j].plot(tt, acc[:, j], lw=.3, color="tab:purple"); ax[j].set_ylabel(f"a_{n}, m/s²"); ax[j].grid(alpha=.3)
    ax[0].set_title(f"{seq}: accelerometer (IMU frame), {1 / np.median(np.diff(ti)):.0f} Hz"); ax[-1].set_xlabel("t, s")
    fig.tight_layout(); fig.savefig(f"{a.out}/accel_axes.png", dpi=130); plt.close(fig)
    print(json.dumps(met["sources"], indent=1))


if __name__ == "__main__":
    main()
