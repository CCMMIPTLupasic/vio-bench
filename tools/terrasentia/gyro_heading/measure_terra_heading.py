"""Replay gyro heading with frozen TerraSentia SP/CT3 camera trajectories. No altitude GT."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def gyro_segments(t, ti, omega, max_gap):
    if ti.ndim != 1 or len(ti) < 2 or omega.shape != (len(ti), 3):
        raise ValueError("Expected gyro timestamps and Nx3 rates")
    if not np.all(np.diff(ti) > 0) or ti[0] > t[0] or ti[-1] < t[-1]:
        raise ValueError("Gyro must be time ordered and cover all camera timestamps")
    active = (ti[1:] > t[0]) & (ti[:-1] < t[-1])
    if np.max(np.diff(ti)[active]) > max_gap:
        raise ValueError(f"Gyro dropout exceeds {max_gap} s")
    # Pack midpoint quadrature steps by ordinal in the frame interval. This
    # evaluates thousands of independent SO(3) products in parallel.
    knots = np.unique(np.r_[t, ti[(ti > t[0]) & (ti < t[-1])]])
    mids = knots[:-1] + np.diff(knots) / 2
    interval = np.searchsorted(t[1:], mids, side="right")
    starts = np.r_[0, np.cumsum(np.bincount(interval))[:-1]]
    step = np.arange(len(mids)) - starts[interval]
    rates = np.column_stack([np.interp(mids, ti, axis) for axis in omega.T])
    return [
        (interval[step == k], np.diff(knots)[step == k, None], rates[step == k])
        for k in range(step.max() + 1)
    ]


def at(t, p, sampled):
    return np.column_stack([np.interp(sampled, t, col) for col in p.T])


def wrap(a):
    return (a + 180) % 360 - 180


def course(chord):
    return np.rad2deg(np.arctan2(chord[:, 1], chord[:, 0]))


def register(p, gt):
    u, _, v = np.linalg.svd((gt - gt.mean(0)).T @ (p - p.mean(0)))
    r = Rotation.from_matrix(u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v)
    return r, gt.mean(0) - r.apply(p.mean(0))


def integrate(t, imu, bias, r0):
    groups = gyro_segments(t, imu[:, 0], imu[:, 1:] - bias, 0.05)
    steps = np.tile(np.eye(3), (len(t) - 1, 1, 1))
    for ii, width, omega in groups:
        steps[ii] = steps[ii] @ Rotation.from_rotvec(width * omega).as_matrix()
    mats = np.tile(r0.as_matrix(), (len(t), 1, 1))
    for i, d in enumerate(steps):
        mats[i + 1] = mats[i] @ d
    return Rotation.from_matrix(mats)


def mid(r):
    return r[:-1] * Rotation.from_rotvec(0.5 * (r[:-1].inv() * r[1:]).as_rotvec())


def horizontal(g):
    lat, lon = np.deg2rad(g[:, 1:3]).T
    e2 = 0.00669437999014
    fact = 1 - e2 * np.sin(lat[0]) ** 2
    return np.column_stack(
        (
            (lon - lon[0]) * 6378137 / np.sqrt(fact) * np.cos(lat[0]),
            (lat - lat[0]) * 6378137 * (1 - e2) / fact**1.5,
        )
    )


def run(src, out):
    out.mkdir(parents=True, exist_ok=True)
    gps = np.loadtxt(src / "inputs/gps.csv", delimiter=",")
    tg = gps[:, 0] / 1e9
    ref = horizontal(gps)
    cam = np.loadtxt(src / "visual/traj_tum.txt")
    t = cam[:, 0]
    tm0 = json.loads((src / "visual/metrics.json").read_text())
    times = np.array(tm0["matched_GPS"])
    matched = np.searchsorted(tg, times)
    # Float-rounding of nanosecond timestamps can differ by one ulp.
    matched = np.array(
        [
            min((max(0, j - 1), min(len(tg) - 1, j)), key=lambda k: abs(tg[k] - ts))
            for j, ts in zip(matched, times)
        ]
    )
    assert np.max(abs(tg[matched] - times)) < 1e-5 and len(matched) == len(set(matched))
    assert np.all((gps[matched, 4] > 0) & (gps[matched, 4] <= 0.02))
    xy = ref[matched]
    windows = np.array(tm0["speed"]["3s"]["starts"])
    travel = at(tg, ref, windows + 3) - at(tg, ref, windows)
    tf = json.loads((src / "inputs/imu-calibration.json").read_text())
    side = json.loads((src / "rotation/terrasentia.json").read_text())
    ic = np.array(tf["T_imu_cam"])
    assert np.allclose(ic, side["T_imu_cam"])
    tfm = {
        (v["parent"], v["child"]): np.array(v["T_parent_child"])
        for v in tf["recorded_TF"]
    }
    names = [
        "base_link",
        "zed2_base_link",
        "zed2_camera_center",
        "zed2_left_camera_frame",
        "zed2_imu_link",
    ]
    bi = np.eye(4)
    for parent, child in zip(names, names[1:]):
        bi = bi @ tfm[parent, child]
    rv = Rotation.from_quat(cam[:, 4:8]) * Rotation.from_matrix(ic[:3, :3]).inv()
    pos = cam[:, 1:4] - rv.apply(ic[:3, 3])
    arm_cam = np.array([0.06, -0.01, -0.37])
    arm = ic[:3, 3] + ic[:3, :3] @ arm_cam
    assert np.allclose(
        pos + rv.apply(arm),
        cam[:, 1:4] + Rotation.from_quat(cam[:, 4:8]).apply(arm_cam),
    )
    # Body-frame steps and initial chassis coordinate basis, x forward, z up.
    basis = rv[0] * Rotation.from_matrix(bi[:3, :3]).inv()
    up = basis.apply([0, 0, 1])
    forward = ic[:3, 2]
    steps = mid(rv).inv().apply(np.diff(pos, axis=0))

    def path(r):
        return pos[0] + np.vstack([np.zeros(3), np.cumsum(mid(r).apply(steps), axis=0)])

    assert np.max(abs(path(rv) - pos)) < 1e-8
    curves = {}
    heights = {}
    angles = {}
    stats = {}

    def score(key, r, p):
        antenna = p + r.apply(arm)
        fixed = basis.inv().apply(antenna - antenna[0])
        sample = at(t, fixed, times)
        q = sample[:, :2]
        qc = q - q.mean(0)
        gc = xy - xy.mean(0)
        # SO(2) rotation only, unit scale. No fitted roll or pitch.
        ang = np.arctan2(
            np.sum(qc[:, 0] * gc[:, 1] - qc[:, 1] * gc[:, 0]), np.sum(qc * gc)
        )
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        aligned = qc @ rot.T + xy.mean(0)
        R, shift = register(sample, np.column_stack([xy, np.zeros(len(xy))]))
        flat = R.apply(sample) + shift
        er = flat - np.column_stack([xy, np.zeros(len(xy))])
        step = at(t, fixed, windows + 3) - at(t, fixed, windows)
        estimated = step[:, :2] @ rot.T
        az = wrap(course(estimated) - course(travel))
        z = fixed[:, 2]
        stats[key] = dict(
            xy_ape_rmse_m=float(np.sqrt(np.mean(np.sum((aligned - xy) ** 2, axis=1)))),
            flat_assumption_3d_ape_m=float(np.sqrt(np.mean(np.sum(er**2, axis=1)))),
            flat_aligned_xy_rmse_m=float(
                np.sqrt(np.mean(np.sum(er[:, :2] ** 2, axis=1)))
            ),
            median_direction_error_deg=float(np.median(abs(az))),
            horizontal_speed_relative_error_median=float(
                np.median(
                    abs(
                        np.linalg.norm(estimated, axis=1)
                        / np.linalg.norm(travel, axis=1)
                        - 1
                    )
                )
            ),
            z_range_m=float(np.ptp(z)),
            z_end_minus_start_m=float(z[-1] - z[0]),
            z_flat_aligned_range_m=float(np.ptp(flat[:, 2])),
        )
        curves[key] = aligned
        heights[key] = z
        angles[key] = az

    score("visual", rv, pos)
    other = np.loadtxt(src / "rotation/traj_tum.txt")
    assert np.array_equal(other[:, 0], t)
    rr = Rotation.from_quat(other[:, 4:8]) * Rotation.from_matrix(ic[:3, :3]).inv()
    score("archived_rotation_ba", rr, other[:, 1:4] - rr.apply(ic[:3, 3]))
    for key, f in [("visual", "visual"), ("archived_rotation_ba", "rotation")]:
        recorded = json.loads((src / f / "metrics.json").read_text())["ape_se3_rmse_m"]
        assert abs(stats[key]["flat_assumption_3d_ape_m"] - recorded) < 1e-4, (
            key,
            recorded,
            stats[key],
        )
    imu_file = src / "inputs/imu.csv"
    digest = hashlib.sha256(imu_file.read_bytes()).hexdigest()
    assert digest == side["imu_sha256"]
    raw = np.loadtxt(imu_file, delimiter=",", usecols=(0, 1, 2, 3))
    raw[:, 0] /= 1e9
    assert np.all(np.diff(raw[:, 0]) > 0)
    imu = raw.copy()
    gaps = np.maximum([raw[0, 0] - t[0], t[-1] - raw[-1, 0]], 0)
    # The robot is stationary at start. Set identity relative rotation for the
    # 16.7 ms before the first recorded sample, then integrate measured rates.
    integration_t = t.copy()
    if raw[0, 0] >= t[1] or raw[-1, 0] < t[-1]:
        raise ValueError(f"IMU endpoint gaps {gaps}")
    integration_t[0] = max(t[0], raw[0, 0])
    bias_info = {}
    for name, interval in [
        ("zero", None),
        ("start_0_4", (0, 4)),
        ("start_0_2", (0, 2)),
        ("start_2_4", (2, 4)),
    ]:
        if interval:
            lo, hi = interval
            m = (raw[:, 0] >= t[0] + lo) & (raw[:, 0] < t[0] + hi)
            bias = raw[m, 1:].mean(0)
        else:
            bias = np.zeros(3)
        bias_info[name] = np.rad2deg(bias).tolist()
        gr = integrate(integration_t, imu, bias, rv[0])

        def correct(axis):
            v = rv.apply(forward)
            g = gr.apply(forward)
            v -= np.outer(v @ axis, axis)
            g -= np.outer(g @ axis, axis)
            assert (
                min(np.linalg.norm(v, axis=1).min(), np.linalg.norm(g, axis=1).min())
                > 0.5
            )
            return Rotation.from_rotvec(
                np.arctan2(np.cross(v, g) @ axis, (v * g).sum(1))[:, None] * axis
            )

        yaw = correct(up)
        h = yaw * rv
        score(name + "_heading", h, path(h))
        if name == "start_0_4":
            for label, orientation in [("heading", h), ("full-gyro", gr)]:
                camera_centers = path(orientation) + orientation.apply(ic[:3, 3])
                camera_rotation = orientation * Rotation.from_matrix(ic[:3, :3])
                np.savetxt(
                    out / (label + "-camera-tum.txt"),
                    np.column_stack([t, camera_centers, camera_rotation.as_quat()]),
                    fmt="%.10f",
                )

            score("full_gyro", gr, path(gr))
            tilt = yaw.inv() * gr
            score("tilt_only", tilt, path(tilt))
            by_imu = correct(rv[0].apply([0, 0, 1])) * rv
            score("initial_imu_z_heading", by_imu, path(by_imu))
            assert (
                np.max(abs(mid(h).inv().apply(np.diff(path(h), axis=0)) - steps)) < 1e-8
            )
    m = (tg >= t[0]) & (tg < t[0] + 4)
    v = t < t[0] + 4
    result = dict(
        sequence="ts_2022_09_06_12h37m11s_four_rows",
        poses=len(t),
        duration_s=t[-1] - t[0],
        gps_matches=len(times),
        chords_3s=len(windows),
        missing_altitudes=bool(np.all(gps[:, 3] == -1)),
        imu_digest=digest,
        imu_count=len(raw),
        maximum_imu_gap_s=float(np.diff(raw[:, 0]).max()),
        imu_unobserved_endpoint_s=gaps.tolist(),
        bias_deg_s=bias_info,
        stationary_gps_span_xy_m=np.ptp(ref[m], axis=0).tolist(),
        stationary_visual_span_xyz_m=np.ptp(cam[v, 1:4], axis=0).tolist(),
        stationary_max_rot_deg=float(
            np.rad2deg((rv[0].inv() * rv[v]).magnitude().max())
        ),
        methods=stats,
    )
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        out / "curves.npz",
        gps_time=times - t[0],
        gt_xy=xy,
        time=t - t[0],
        window_mid_s=windows + 1.5 - t[0],
        **{"xy_" + k: v for k, v in curves.items()},
        **{"height_" + k: v for k, v in heights.items()},
        **{"angle_" + k: v for k, v in angles.items()},
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    run(args.source, args.out)
