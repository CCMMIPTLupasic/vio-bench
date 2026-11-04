"""Error-state EKF: IMU propagation + speed from the two-frame stereo VO (landmarks/stereo_speed.py pairs) + ground-robot
constraints, ROVER T265. Offline, on the saved per-pair output, so no frames are needed.

State: R (world <- IMU), v (world, IMU point), b_g, b_a; error state [dtheta, dv, db_g, db_a] (12), right perturbation.
  predict  every IMU sample: R <- R exp((w - b_g) dt), v <- v + (R (a - b_a) + g) dt
  update   VO   |v_c| = |R^T v + w x r_c| = camera speed of one pair (|c| / dt), sigma from the pair quality, chi2 gate
           NHC  lateral and vertical body velocity of the IMU point ~ 0 (wheeled robot), sigma grows with |w|
           ZUPT v = 0 when the IMU is still (gyro + accel std over 0.5 s below a threshold)
The prism velocity v_p = v + R (w x r_p) is integrated over 1 / 3 s windows and compared with the GT prism displacement,
the same windows as stereo_speed.summarize (raw VO = mean of the pair prism speeds in the window).
Noise and sigma constants are fixed a priori (Kalibr x 2, quality model below), not tuned on the GT.

    pixi run python -m landmarks.speed_ekf --seq park_2023-07-31 --pairs results/fl/stereo_speed/park_2023-07-31_pairs.npy \
        --out results/fl/speed_ekf
IMU: data/rover/<seq>/raw/imu.txt (t, acc xyz, gyro xyz; tools/rover/fetch_subset.py fetch <seq> --max-seconds 0.2).
"""
import argparse
import json
import os

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot

from landmarks.flowcache import Gyro, gt_disp

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "rover")
G = 9.81
NOISE_X = 2.0                       # Kalibr densities x 2, as the VIO configs
SIG_BA0, SIG_BG0 = 0.2, 0.005       # initial bias sigmas (m/s^2, rad/s)
VO_REL0, VO_ABS0 = 0.10, 0.03       # VO speed sigma = VO_REL0 * s + VO_ABS0, inflated by the pair quality
NHC_SIG0, NHC_SIG_W = 0.05, 0.3     # m/s, + m/s per rad/s (unknown axle lever arm)
ZUPT_SIG = 0.01
STILL_WIN, STILL_GYRO, STILL_ACC = 0.5, 0.01, 0.05   # s, rad/s std, m/s^2 std
GATE = 9.0                          # chi2, 1 dof -> 3 sigma


def skew(x):
    return np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])


def load(seq, pairs, K=3):
    c = yaml.safe_load(open(os.path.join(ROOT, "calib_t265.yaml")))
    T_ci = np.array(c["cam0"]["T_cam_imu"])
    r_c = -T_ci[:3, :3].T @ T_ci[:3, 3]                              # camera centre in the IMU frame
    r_p = np.array(c["prism"]["position_in_imu"], float)
    q = c["imu"]
    imu = np.loadtxt(os.path.join(ROOT, seq, "raw", "imu.txt"), delimiter=",")
    imu = imu[np.argsort(imu[:, 0])]
    imu = imu[np.r_[True, np.diff(imu[:, 0]) > 0]]
    g = np.loadtxt(os.path.join(ROOT, seq, "gt_tum.txt"))
    P = np.load(pairs)
    if P.shape[1] == 8:                                               # 29.10 format: t_a, K, |c|, |dp|, inl, n, res, Zmed
        P = np.c_[P[:, 0], P[:, 0] + P[:, 1] / 30.0, P[:, 1:]]
    P = P[P[:, 2] == K]                                               # contiguous non-overlapping pairs at step = K
    return dict(imu=imu, gt=g, pairs=P, r_c=r_c, r_p=r_p, R_ci=T_ci[:3, :3],
                n_g=q["gyroscope_noise_density"] * NOISE_X, n_a=q["accelerometer_noise_density"] * NOISE_X,
                w_g=q["gyroscope_random_walk"] * NOISE_X, w_a=q["accelerometer_random_walk"] * NOISE_X)


def vo_sigma(s, inl, res):
    q = 1.0 + 4.0 * np.clip(1 - inl, 0, 1) + 2.0 * np.clip(res - 0.3, 0, None)   # quality inflation, a priori
    return (VO_REL0 * s + VO_ABS0) * q


class EKF:
    def __init__(self, R0, bg0, D):
        self.R, self.v, self.bg, self.ba = R0, np.zeros(3), bg0, np.zeros(3)
        self.P = np.diag([1e-4] * 3 + [1e-4] * 3 + [SIG_BG0 ** 2] * 3 + [SIG_BA0 ** 2] * 3)
        self.D = D
        self.gv = np.array([0, 0, -G])

    def predict(self, w, a, dt):
        D = self.D
        wc, ac = w - self.bg, a - self.ba
        F = np.eye(12)
        F[0:3, 0:3] = Rot.from_rotvec(-wc * dt).as_matrix()
        F[0:3, 6:9] = -np.eye(3) * dt
        F[3:6, 0:3] = -self.R @ skew(ac) * dt
        F[3:6, 9:12] = -self.R * dt
        Q = np.diag([D["n_g"] ** 2 * dt] * 3 + [D["n_a"] ** 2 * dt] * 3 + [D["w_g"] ** 2 * dt] * 3 + [D["w_a"] ** 2 * dt] * 3)
        self.v = self.v + (self.R @ ac + self.gv) * dt
        self.R = self.R @ Rot.from_rotvec(wc * dt).as_matrix()
        self.P = F @ self.P @ F.T + Q

    def update(self, r, H, Rm, gate=None):
        S = H @ self.P @ H.T + Rm
        Si = np.linalg.inv(S)
        d2 = float(r @ Si @ r)
        if gate is not None and d2 > gate:
            return False
        Kg = self.P @ H.T @ Si
        dx = Kg @ r
        self.R = self.R @ Rot.from_rotvec(dx[0:3]).as_matrix()
        self.v += dx[3:6]; self.bg += dx[6:9]; self.ba += dx[9:12]
        I_KH = np.eye(12) - Kg @ H
        self.P = I_KH @ self.P @ I_KH.T + Kg @ Rm @ Kg.T
        return True

    def body_vel_jac(self):
        """v_B = R^T v and d v_B / d[dtheta, dv]."""
        vB = self.R.T @ self.v
        return vB, skew(vB), self.R.T


def nhc_axes(D):
    """Body axes and the axle lever arm for the NHC, self-calibrated without GT from a VO-only run: the forward axis is
    the main direction of the body velocity, the up axis the direction with the least of it, and the IMU sits d ahead of
    the turning centre, where the lateral velocity is d * w_up (least squares over turns)."""
    rec = []
    run(D, use_nhc=False, use_zupt=False, rec=rec)
    vB, w = np.array([r[0] for r in rec]), np.array([r[1] for r in rec])
    m = np.linalg.norm(vB, axis=1) > 0.3
    ev, V = np.linalg.eigh(vB[m].T @ vB[m])
    fwd, up = V[:, 2], V[:, 0]
    fwd *= np.sign(np.median(vB[m] @ fwd))
    up *= np.sign(up @ D["imu"][:200, 1:4].mean(0))
    lat = np.cross(up, fwd)
    wu = w[m] @ up
    d = float((vB[m] @ lat) @ wu / (wu @ wu))
    return fwd, lat, up, d


def run(D, use_nhc, use_zupt, use_vo=True, rec=None, axes=None):
    imu, P = D["imu"], D["pairs"]
    t, acc, gyr = imu[:, 0], imu[:, 1:4], imu[:, 4:7]
    t0 = max(t[0], P[0, 0])
    s0 = (t >= t0) & (t < t0 + 1.0)
    up = acc[s0].mean(0); up /= np.linalg.norm(up)
    R0 = Rot.align_vectors([[0, 0, 1.0]], [up])[0].as_matrix()        # world z up, yaw arbitrary (speed only)
    still0 = gyr[s0].std(0).max() < STILL_GYRO
    ekf = EKF(R0, gyr[s0].mean(0) if still0 else np.zeros(3), D)
    fwd, lat, bup, d = axes if axes is not None else (None, None, None, 0.0)
    # still flags from rolling std of |gyro| and |acc|
    n = max(int(STILL_WIN / np.median(np.diff(t))), 2)
    roll = lambda x: np.sqrt(np.maximum(np.convolve(x ** 2, np.ones(n) / n, "same") - np.convolve(x, np.ones(n) / n, "same") ** 2, 0))
    still = (roll(np.linalg.norm(acc, axis=1)) < STILL_ACC) & (roll(np.linalg.norm(gyr, axis=1)) < STILL_GYRO)
    tm = 0.5 * (P[:, 0] + P[:, 1])
    order = np.argsort(tm)
    P, tm = P[order], tm[order]
    j, out, stats = 0, [], dict(vo_used=0, vo_gated=0, vo_nan=0, zupt=0)
    i0 = np.searchsorted(t, t0)
    for i in range(i0 + 1, len(t)):
        dt = t[i] - t[i - 1]
        if dt <= 0 or dt > 0.1:
            continue
        ekf.predict(gyr[i - 1], acc[i - 1], dt)
        w = gyr[i] - ekf.bg
        while use_vo and j < len(P) and tm[j] <= t[i]:
            s = P[j, 3] / (P[j, 1] - P[j, 0])
            if not np.isfinite(s):
                stats["vo_nan"] += 1; j += 1; continue
            vB, JvB_th, JvB_v = ekf.body_vel_jac()
            u = vB + np.cross(w, D["r_c"])
            nu = max(np.linalg.norm(u), 1e-6)
            H = np.zeros((1, 12)); H[0, 0:3] = u @ JvB_th / nu; H[0, 3:6] = u @ JvB_v / nu
            sig = vo_sigma(s, P[j, 5], P[j, 7])
            ok = ekf.update(np.array([s - nu]), H, np.array([[sig ** 2]]), gate=GATE if nu > 0.05 else None)
            stats["vo_used" if ok else "vo_gated"] += 1
            j += 1
        if rec is not None and i % 4 == 0:
            rec.append((ekf.R.T @ ekf.v, w))
        if use_nhc and i % 4 == 0:                                       # 50 Hz, at the turning centre
            vB, JvB_th, JvB_v = ekf.body_vel_jac()
            E = np.stack([lat, bup])
            H = np.zeros((2, 12)); H[:, 0:3] = E @ JvB_th; H[:, 3:6] = E @ JvB_v
            sg = NHC_SIG0 + NHC_SIG_W * np.linalg.norm(w)
            ekf.update(-(E @ vB - np.array([d * (w @ bup), 0.0])), H, np.eye(2) * sg ** 2)
        if use_zupt and still[i] and i % 4 == 0:
            H = np.zeros((3, 12)); H[:, 3:6] = np.eye(3)
            ekf.update(-ekf.v, H, np.eye(3) * ZUPT_SIG ** 2)
            stats["zupt"] += 1
        if i % 4 == 0:
            vp = ekf.v + ekf.R @ np.cross(w, D["r_p"])
            out.append((t[i], *vp, np.sqrt(ekf.P[3, 3] + ekf.P[4, 4] + ekf.P[5, 5]), *ekf.ba, *ekf.bg))
    return np.array(out), stats


def windows(tg, pg, ts, vp=None, pairs=None):
    """1 / 3 s window speed errors: EKF = |integral of v_p| / W; raw VO = mean of the pair prism speeds."""
    res = {}
    for W in (1.0, 3.0):
        t0s = np.arange(ts[0], ts[-1] - W, W)
        vg = gt_disp(tg, pg, t0s, t0s + W) / W
        if vp is not None:
            dt = np.diff(ts, prepend=ts[0])
            cum = np.cumsum(vp * dt[:, None], axis=0)
            I = lambda x: np.stack([np.interp(x, ts, cum[:, k]) for k in range(3)], 1)
            ve = np.linalg.norm(I(t0s + W) - I(t0s), axis=1) / W
            cs = np.cumsum(np.linalg.norm(vp, axis=1) * dt)                # path speed, the raw-VO protocol
            vs = (np.interp(t0s + W, ts, cs) - np.interp(t0s, ts, cs)) / W
        else:
            sp = pairs[:, 4] / (pairs[:, 1] - pairs[:, 0])
            b = np.floor((pairs[:, 0] - t0s[0]) / W).astype(int)
            ve = np.array([np.nanmean(sp[b == k]) if np.isfinite(sp[b == k]).any() else np.nan for k in range(len(t0s))])
        m = (vg > 0.1) & np.isfinite(ve)
        rr = np.abs(ve[m] - vg[m]) / vg[m]
        res[f"{W:g}s"] = dict(rel_med=float(np.median(rr)), rel_p90=float(np.percentile(rr, 90)),
                              ratio_med=float(np.median(ve[m] / vg[m])), n=int(m.sum()))
        if vp is not None:
            rp = np.abs(vs[m] - vg[m]) / vg[m]
            res[f"{W:g}s"].update(path_rel_med=float(np.median(rp)), path_rel_p90=float(np.percentile(rp, 90)))
    return res


def raw_chord(D, fwd):
    """No filter: pair prism displacement |dp| along the forward axis rotated by the integrated gyro, as vectors, so the
    raw VO is scored on the GT chord like the EKF (the mean pair speed is a path speed and loses on turns)."""
    P = D["pairs"]
    gy = Gyro(D["imu"][:, 0], D["imu"][:, 4:7], still_s=2.0)
    tm = 0.5 * (P[:, 0] + P[:, 1])
    v = (P[:, 4] / (P[:, 1] - P[:, 0]))[:, None] * (gy.slerp(np.clip(tm, gy.t[0], gy.t[-1])).as_matrix() @ fwd)
    v[~np.isfinite(v).all(1)] = 0
    return tm, v


VARIANTS = {"imu_only": dict(use_vo=False, use_nhc=True, use_zupt=True), "vo": dict(use_nhc=False, use_zupt=False),
            "vo_nhc": dict(use_nhc=True, use_zupt=False), "vo_nhc_zupt": dict(use_nhc=True, use_zupt=True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = load(a.seq, a.pairs, a.K)
    tg, pg = D["gt"][:, 0], D["gt"][:, 1:4]
    P = D["pairs"]
    span = (P[0, 0], P[-1, 1])
    res = {"raw_vo": windows(tg, pg, np.array(span), pairs=P)}
    axes = nhc_axes(D)
    cz = D["R_ci"].T @ np.array([0, 0, 1.0])
    res["nhc_axes"] = dict(fwd=axes[0].round(4).tolist(), up=axes[2].round(4).tolist(), lever_d_m=round(axes[3], 3),
                           fwd_vs_cam_deg=round(float(np.degrees(np.arccos(np.clip(axes[0] @ cz, -1, 1)))), 2))
    print(a.seq, "NHC axes", res["nhc_axes"], flush=True)
    tm, v = raw_chord(D, axes[0])
    res["raw_vo_chord"] = windows(tg, pg, tm, vp=v)
    for name, kw in VARIANTS.items():
        X, st = run(D, axes=axes, **kw)
        X = X[(X[:, 0] >= span[0]) & (X[:, 0] <= span[1])]
        res[name] = dict(windows(tg, pg, X[:, 0], vp=X[:, 1:4]), **st, ba_end=X[-1, 5:8].round(4).tolist(),
                         bg_end=X[-1, 8:11].round(5).tolist(), sig_v_med=float(np.median(X[:, 4])))
        np.save(f"{a.out}/{a.seq}__{name}.npy", X)
    for k, r in res.items():
        if "1s" not in r:
            continue
        print(f"{a.seq:28s} {k:12s} 1s med {r['1s']['rel_med']:.3f} p90 {r['1s']['rel_p90']:.3f} ratio {r['1s']['ratio_med']:.2f}"
              f" | 3s med {r['3s']['rel_med']:.3f} p90 {r['3s']['rel_p90']:.3f} ratio {r['3s']['ratio_med']:.2f}"
              + (f" | path-speed 3s med {r['3s']['path_rel_med']:.3f} p90 {r['3s']['path_rel_p90']:.3f}" if "path_rel_med" in r["3s"] else "")
              + (f" | vo used {r['vo_used']} gated {r['vo_gated']} zupt {r['zupt']}" if "vo_used" in r else ""), flush=True)
    json.dump(res, open(f"{a.out}/{a.seq}__K{a.K}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
