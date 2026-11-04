#!/usr/bin/env python
"""Accelerations of the rover on a ROVER sequence: tangential (along the path) and radial (centripetal, sideways).

Three independent estimates, all in the robot body frame B (x forward, y left, z up; see orientation_rover.py):
  * GT        prism position (total station, ~2 Hz) -> smoothing spline -> v, a.
              tangential a_t = d|v|/dt,  radial a_r = (v x a)_z / |v| = |v| * heading rate (left turn positive)
  * gyro x GT radial a_r = omega_z * |v_GT|  (VN-100 gyro z, low-passed): the cleanest radial estimate
  * IMU       accelerometer minus gravity (tilt from the VN-100 AHRS), low-passed: x -> a_t, y -> a_r.
              Any tilt error leaks g*sin(err) into it (1 deg -> 0.17 m/s^2), and the wheel vibration is
              +-2-5 m/s^2 raw, so only the low-passed trend is comparable.
Stale GT samples (repeated position) are dropped before the fit.

usage: pixi run python eval/accel_rover.py [--seqs park_2023-07-31] [--lp 0.5]
       -> results/accel/rover/<seq>/accel.png, radial_map.png, metrics.json
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import make_smoothing_spline  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402

from orientation_rover import G, load_calib, load_gt, load_t265_imu, load_vn100  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MIN_SPEED = 0.15  # m/s, radial/tangential from GT is meaningless below this
GT_LAM = 0.5      # smoothing-spline penalty for the GT position (s^3 m^2 scale; ~1 s effective window)


def lowpass(t, x, fc):
    fs = 1.0 / np.median(np.diff(t))
    return sosfiltfilt(butter(4, fc, fs=fs, output="sos"), x, axis=0)


def gt_kinematics(seq):
    t, p = load_gt(seq)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 0])
    t, p = t[keep], p[keep]
    sp = [make_smoothing_spline(t - t[0], p[:, k], lam=GT_LAM) for k in range(2)]
    tg = np.arange(t[0], t[-1], 0.05)
    v = np.stack([s.derivative(1)(tg - t[0]) for s in sp], 1)
    a = np.stack([s.derivative(2)(tg - t[0]) for s in sp], 1)
    spd = np.linalg.norm(v, axis=1)
    u = v / np.maximum(spd, 1e-6)[:, None]
    a_t = (a * u).sum(1)
    a_r = u[:, 0] * a[:, 1] - u[:, 1] * a[:, 0]
    pos = np.stack([s(tg - t[0]) for s in sp], 1)
    return tg, pos, spd, a_t, a_r, (t, p)


def imu_linear(t, acc, R_wB_at_t):
    """Specific force in B minus gravity expressed in B (tilt from an AHRS)."""
    g_B = np.einsum("nji,j->ni", R_wB_at_t, np.array([0, 0, G]))  # R^T g
    return acc - g_B


def analyse(seq, out, fc):
    out.mkdir(parents=True, exist_ok=True)
    tg, pos, spd, at_gt, ar_gt, (t_raw, p_raw) = gt_kinematics(seq)
    t0 = tg[0]
    t_v, R_v, acc_v, gyr_v = load_vn100(seq)
    t_i, acc_i, gyr_i = load_t265_imu(seq, load_calib())

    lin_v = lowpass(t_v, imu_linear(t_v, acc_v, R_v), fc)
    # T265 has no AHRS: use the VN-100 attitude (same rigid body, frames already in B)
    idx = np.clip(np.searchsorted(t_v, t_i), 0, len(t_v) - 1)
    lin_i = lowpass(t_i, imu_linear(t_i, acc_i, R_v[idx]), fc)
    wz_v = lowpass(t_v, gyr_v[:, 2], fc)
    wz_i = lowpass(t_i, gyr_i[:, 2], fc)

    # everything on the GT grid
    on = lambda ts, x: np.interp(tg, ts, x, left=np.nan, right=np.nan)  # noqa: E731
    ar_gyro_v = on(t_v, wz_v) * spd
    ar_gyro_i = on(t_i, wz_i) * spd
    ax_v, ay_v = on(t_v, lin_v[:, 0]), on(t_v, lin_v[:, 1])
    ax_i, ay_i = on(t_i, lin_i[:, 0]), on(t_i, lin_i[:, 1])
    at_gt_f = lowpass(tg, at_gt, fc); ar_gt_f = lowpass(tg, ar_gt, fc)
    mv = spd > MIN_SPEED

    def cmp(x, ref):
        m = mv & np.isfinite(x) & np.isfinite(ref)
        return dict(rmse=float(np.sqrt(np.mean((x[m] - ref[m]) ** 2))), bias=float(np.mean(x[m] - ref[m])),
                    corr=float(np.corrcoef(x[m], ref[m])[0, 1]))

    pct = lambda x: {f"p{q}": float(np.nanpercentile(np.abs(x[mv]), q)) for q in (50, 95, 99)}  # noqa: E731
    met = dict(seq=seq, lowpass_hz=fc, moving_s=float(mv.sum() * 0.05), speed=dict(
                   mean=float(spd[mv].mean()), max=float(spd.max())),
               abs_radial_gyro_x_v=pct(ar_gyro_v), abs_radial_gt=pct(ar_gt_f), abs_tangential_gt=pct(at_gt_f),
               min_turn_radius_m=float(np.nanpercentile((spd ** 2 / np.abs(ar_gyro_v))[mv], 1)),
               radial_vs_gyro=dict(gt=cmp(ar_gt_f, ar_gyro_v), vn100_ay=cmp(ay_v, ar_gyro_v), t265_ay=cmp(ay_i, ar_gyro_v)),
               tangential_vs_gt=dict(vn100_ax=cmp(ax_v, at_gt_f), t265_ax=cmp(ax_i, at_gt_f)))

    # ---- time series
    T = tg - t0
    fig, ax = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
    ax[0].plot(T, spd, c="k", lw=1); ax[0].set_ylabel("|v|, m/s")
    ax2 = ax[0].twinx(); ax2.plot(T, np.rad2deg(on(t_v, wz_v)), c="tab:purple", lw=0.7, alpha=0.7)
    ax2.set_ylabel("yaw rate ω_z, °/s", color="tab:purple")
    ax[0].set_title(f"{seq}: speed and yaw rate (VN-100 gyro, low-pass {fc} Hz)")

    ax[1].plot(T, ax_i, c="tab:red", lw=0.6, alpha=0.7, label="T265 accel x − g (VN tilt)")
    ax[1].plot(T, ax_v, c="tab:purple", lw=0.6, alpha=0.8, label="VN-100 accel x − g")
    ax[1].plot(T, at_gt_f, c="k", lw=1.2, label="GT d|v|/dt")
    ax[1].set_ylabel("a_t, m/s²"); ax[1].set_title("tangential (longitudinal) acceleration")

    ax[2].plot(T, ay_i, c="tab:red", lw=0.6, alpha=0.6, label="T265 accel y − g (VN tilt)")
    ax[2].plot(T, ay_v, c="tab:purple", lw=0.6, alpha=0.7, label="VN-100 accel y − g")
    ax[2].plot(T, ar_gyro_v, c="tab:green", lw=1.2, label="ω_z · |v_GT|  (VN-100 gyro)")
    ax[2].plot(T, ar_gt_f, c="k", lw=1.0, label="GT  |v|·ψ̇")
    ax[2].set_ylabel("a_r, m/s²  (left +)"); ax[2].set_title("radial (centripetal) acceleration")

    ax[3].plot(T, ar_gyro_v, c="tab:green", lw=1.0, label="ω_z · |v| (VN-100)")
    ax[3].plot(T, ar_gyro_i, c="tab:red", lw=0.7, alpha=0.7, label="ω_z · |v| (T265)")
    ax[3].plot(T, ar_gt_f, c="k", lw=0.9, label="GT |v|·ψ̇")
    ax[3].set_ylabel("a_r, m/s²"); ax[3].set_xlabel("t, s")
    ax[3].set_title("radial acceleration, zoom on the clean estimates")
    for a in ax[1:]:
        a.axhline(0, c="0.6", lw=0.5); a.legend(fontsize=8, loc="upper right", ncol=2); a.grid(alpha=0.3)
    ax[0].grid(alpha=0.3)
    for a in ax:  # shade standing
        a.fill_between(T, 0, 1, where=~mv, color="0.85", alpha=0.5, transform=a.get_xaxis_transform(), lw=0)
    fig.tight_layout(); fig.savefig(out / "accel.png", dpi=130); plt.close(fig)

    # ---- map + distributions
    fig = plt.figure(figsize=(14, 6))
    a0 = fig.add_subplot(1, 2, 1)
    lim = np.nanpercentile(np.abs(ar_gyro_v[mv]), 99)
    sc = a0.scatter(pos[mv, 0], pos[mv, 1], c=ar_gyro_v[mv], cmap="coolwarm", vmin=-lim, vmax=lim, s=4)
    a0.plot(pos[0, 0], pos[0, 1], "k^", ms=8); a0.set_aspect("equal"); a0.grid(alpha=0.3)
    a0.set_xlabel("x, m"); a0.set_ylabel("y, m"); a0.set_title("path coloured by radial accel ω_z·|v| (left turn = red)")
    fig.colorbar(sc, ax=a0, label="a_r, m/s²", shrink=0.8)
    a1 = fig.add_subplot(2, 2, 2)
    b = np.linspace(-lim * 1.2, lim * 1.2, 80)
    a1.hist(ar_gyro_v[mv], b, alpha=0.6, color="tab:green", label="radial ω_z·|v|")
    a1.hist(at_gt_f[mv], b, alpha=0.5, color="k", label="tangential GT")
    a1.set_yscale("log"); a1.legend(fontsize=8); a1.set_xlabel("m/s²"); a1.set_title("distribution while moving")
    a2 = fig.add_subplot(2, 2, 4)
    m = mv & np.isfinite(ay_v)
    a2.scatter(ar_gyro_v[m], ay_v[m], s=1, alpha=0.3, c="tab:purple", label="VN-100 a_y − g")
    a2.scatter(ar_gyro_v[m], ar_gt_f[m], s=1, alpha=0.3, c="k", label="GT |v|·ψ̇")
    a2.plot([-lim, lim], [-lim, lim], c="tab:green", lw=1)
    a2.set_xlabel("ω_z·|v|, m/s²"); a2.set_ylabel("m/s²"); a2.legend(fontsize=8, markerscale=8); a2.grid(alpha=0.3)
    a2.set_title("radial: accelerometer / GT vs gyro estimate")
    fig.tight_layout(); fig.savefig(out / "radial_map.png", dpi=130); plt.close(fig)

    (out / "metrics.json").write_text(json.dumps(met, indent=1))
    return met


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["park_2023-07-31"])
    ap.add_argument("--lp", type=float, default=0.5, help="low-pass cut-off for IMU / GT accelerations, Hz")
    a = ap.parse_args()
    for s in a.seqs:
        print(json.dumps(analyse(s, ROOT / "results/accel/rover" / s, a.lp), indent=1))


if __name__ == "__main__":
    main()
