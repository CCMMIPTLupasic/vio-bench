"""Replay motion calibration, gyro course and stereo scale with no GT input."""
import argparse
from contextlib import contextmanager, nullcontext
import subprocess
import hashlib
from dataclasses import asdict
import json
from functools import lru_cache
from pathlib import Path
import sys

import cv2
import numpy as np

from .motion_bias import apply_heading, calibrate, integrate
from .packet_workers import ordered_observer
from .packet_scale import integrated_rotation, packet_observer, refine


@contextmanager
def translation_job(plan, dataset, native, target):
    """Run translation projection while calibrating on the unmodified poses."""
    command = [sys.executable, "-m", "tools.native_joint.run_landmarks",
               "--plan", str(plan), "--dataset", dataset,
               "--refine-native-translation", str(native), "--prefetch-depth",
               "--out", str(target)]
    with subprocess.Popen(command) as process:
        def result():
            status = process.wait()
            if status:
                raise subprocess.CalledProcessError(status, command)
            # Keep the original TUM round-trip, including its rounding.
            return np.loadtxt(target / "traj_tum.txt", ndmin=2)

        try:
            yield result
        finally:
            if process.poll() is None:
                process.terminate()


def checked_trajectory(native, projected):
    if (native.ndim != 2 or native.shape[1] != 8 or native.shape != projected.shape
            or not np.array_equal(native[:, 0], projected[:, 0])
            or not np.isfinite(native).all() or not np.isfinite(projected).all()
            or not np.all(np.diff(native[:, 0]) > 0)):
        raise ValueError("Expected matched, increasing native and projected pose clocks")
    return projected


def run(case, native, projected, out, *, joint=False, retain_first_tilt=False, parallax_px=10.,
        packet_noise=None, workers=1, warmup=20, update=10, interpolation="hold",
        tilt_speed_mps=None, tilt_span_s=5.):
    from online_depth import OnlineDepthSequence
    from rgbd_inputs import RGBDSequence
    from temporal_depth import sample_maps

    args = case["argv"]
    def arg(key):
        return args[args.index(key)+1]

    raw = Path(case["config"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != case["config_sha256"]:
        raise ValueError("IMU configuration hash mismatch")
    cfg = json.loads(raw)
    if hashlib.sha256(Path(cfg["imu_csv"]).read_bytes()).hexdigest() != cfg["imu_sha256"]:
        raise ValueError("IMU measurements hash mismatch")
    imu = np.loadtxt(cfg["imu_csv"], delimiter=",", comments="#")
    stamps, rates = imu[:, 0]*1.e-9 + cfg["time_offset_s"], imu[:, 1:4]
    T = np.asarray(cfg["T_imu_cam"])
    expected = {"m3ed": "m3ed_tree_tunnel_disparity_plus_1.5px_v1",
                "rosario": "rosario_sequence03_rectified_rays_v1"}.get(case["dataset"])
    provider = OnlineDepthSequence if expected else RGBDSequence
    seq = provider(arg("--asl"), z_min=.3, z_max=float(arg("--z-max")),
                   max_dt_ms=float(arg("--depth-max-dt-ms")), missing_policy="visual",
                   noise_model="disparity", sigma_disp_px=.5)
    if expected and seq.identity.get("depth_geometry") != expected:
        raise ValueError("Calibrated depth model was not enabled")
    c = seq.intrinsics
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0., 0., 1.]])
    checked_trajectory(native, native if callable(projected) else projected)
    t = native[:, 0]
    camera = np.array([int(a)*1.e-9 for a, _ in seq.rows[:case["frames"]]])
    ids = camera.searchsorted(t-2e-6)
    if ids[-1] >= len(camera) or np.any(abs(camera[ids]-t) > 2e-6):
        raise ValueError("Missing source frame")

    @lru_cache(maxsize=3)
    def image(i):
        name = seq.rows[ids[i]][1]
        img = cv2.imread(str(seq.root/"mav0/cam0/data"/name), cv2.IMREAD_GRAYSCALE)
        if img is None or img.shape != seq.shape:
            raise ValueError(f"Missing or incompatible frame {name}")
        return img

    def depth(i):
        stamp, name = seq.rows[ids[i]]
        return seq.load(int(stamp), name)

    offset = t.searchsorted(stamps[0])
    stop = t.searchsorted(stamps[-1], side="right")
    if stop-offset < 2:
        raise ValueError("Insufficient IMU coverage")
    raw_gyro = integrate(t[offset:stop], stamps, rates, interpolation=interpolation)
    updates = [(int(i+offset), b) for i, b in calibrate(
        native[offset:stop], raw_gyro, T, K, lambda j: image(j+offset), warmup=warmup, update=update)]
    gyro, covered = integrated_rotation(t, stamps, rates, updates, interpolation=interpolation)
    if callable(projected):
        projected = checked_trajectory(native, projected())
    course = projected if joint else apply_heading(projected, stamps, rates, T, updates,
                                                    interpolation=interpolation)
    if retain_first_tilt:
        if not joint or not updates:
            raise ValueError("Tilt comparison requires joint replay and a motion anchor")
        from .course_factor import retain_tilt
        course = retain_tilt(native, course, updates[0][0], T)
    fmt = ["%d", "%d", "%.10g", "%d"]
    header = "end_pose_index,bridge,gain,support"
    starts = (k for k in range(0, len(course)-2, 2)
              if ids[k+2]-ids[k] == 2 and np.all(covered[k:k+3]))

    def factory():
        return packet_observer(image, depth, sample_maps)

    with ordered_observer(factory, starts, workers) as observe:
        if packet_noise is None:
            pred, history = refine(course, ids, gyro, covered, observe, K, T, parallax_px)
        else:
            from .joint_packet import refine_joint
            if packet_noise.parallax != parallax_px:
                raise ValueError("Inconsistent parallax thresholds")
            pred, history = refine_joint(course, ids, gyro, covered, observe, K, T, packet_noise)
            fmt += ["%.10g"]*3
            header += ",rotation_norm_rad,bias_norm_rad_s,delta_gain"
    tilt = None
    if tilt_speed_mps is not None:
        from .tilt_reference import correct_tilt
        pred, tilt = correct_tilt(pred, stamps, imu[:, 4:7], speed_mps=tilt_speed_mps,
                                  span_s=tilt_span_s)
    out.mkdir(parents=True, exist_ok=False)
    if tilt is not None:
        np.savetxt(out/"tilt.csv", tilt, delimiter=",",
                   header="elapsed_s,speed_mps,weight,tilt_rad")
    if updates:
        from .course_factor import write_reference
        write_reference(out/"course.npz", native, camera, stamps, rates, updates, T,
                        interpolation=interpolation)
    np.savetxt(out/"traj_tum.txt", pred, fmt="%.17g")
    np.savetxt(out/"course.txt", course, fmt="%.17g")
    np.savetxt(out/"packet.csv", np.asarray(history).reshape(-1, len(fmt)), delimiter=",",
               fmt=fmt, header=header)
    summary = dict(poses=len(pred), dataset=case["dataset"], joint_input=joint, retain_first_tilt=retain_first_tilt,
                   parallax_px=parallax_px, packets=len(history),
                   bias_warmup=warmup, bias_update=update, gyro_interpolation=interpolation,
                   bridge=sum(int(row[1]) for row in history),
                   scaled=sum(row[3] >= (packet_noise.min_tracks if packet_noise else 10)
                              for row in history),
                   depth_geometry=seq.identity.get("depth_geometry"),
                   bias_updates=[dict(index=i, bias_rad_s=b.tolist()) for i, b in updates])
    if workers > 1:
        summary["packet_workers"] = workers
    if tilt is not None:
        summary["accelerometer_tilt"] = dict(speed_mps=tilt_speed_mps, span_s=tilt_span_s,
                                              active=int(np.sum(tilt[:, 2] > 0)))
    if packet_noise is not None:
        summary["joint_packet"] = asdict(packet_noise)
    (out/"scope.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return pred, course, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--bias-warmup", type=int, default=20, help="Moving blocks before first calibration")
    parser.add_argument("--bias-update", type=int, default=10, help="Moving blocks between bias updates")
    parser.add_argument("--tilt-speed-mps", type=float,
                        help="Enable accelerometer tilt correction with half weight at this speed")
    parser.add_argument("--tilt-span-s", type=float, help="Trailing window for accelerometer tilt (default 5 s)")
    parser.add_argument("--gyro-interpolation", choices=("hold", "linear"), default="hold",
                        help="Rate interpolation after the native graph, linear waits for one more gyro sample")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--native", type=Path, required=True, help="Calibration pass in TUM body frame")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--projected", type=Path, help="Translation-refined TUM input")
    inputs.add_argument("--project-into", type=Path,
                        help="Compute translation in parallel with calibration, saving to a new directory")
    parser.add_argument("--joint", action="store_true", help="Course already constrained inside BA")
    parser.add_argument("--retain-first-tilt", action="store_true",
                        help="Diagnostic with --joint, restore first-pass tilt before estimating scale")
    parser.add_argument("--parallax-px", type=float, default=10.)
    parser.add_argument("--packet-workers", type=int, default=1,
                        help="Parallel CPU workers for offline optical-flow observations")
    parser.add_argument("--joint-packet", action="store_true",
                        help="Refine two rotations, local gyro bias and scale together after BA")
    parser.add_argument("--packet-anchor-m", type=float, help="Past scale drift prior distance in metres")
    parser.add_argument("--packet-angle", type=float, help="Orientation anchor noise in rad")
    parser.add_argument("--packet-camera-y-angle", type=float,
                        help="Override the anchor SD around camera Y in rad, without changing gyro noise")
    parser.add_argument("--packet-min-tracks", type=int,
                        help="Minimum accepted directed matches per triplet (default 10)")
    parser.add_argument("--packet-cross-track-px", type=float,
                        help="Upper bound on perpendicular image error in pixels (default 1)")
    parser.add_argument("--packet-depth-rel", type=float, help="Relative depth uncertainty")
    parser.add_argument("--packet-end-weight", type=float, help="Last orientation precision multiplier")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.tilt_span_s is not None and args.tilt_speed_mps is None:
        parser.error("--tilt-span-s requires --tilt-speed-mps")
    packet_noise = None
    options = dict(anchor_distance=args.packet_anchor_m, angle=args.packet_angle, depth_rel=args.packet_depth_rel,
                   camera_y_angle=args.packet_camera_y_angle,
                   min_tracks=args.packet_min_tracks, cross_track_px=args.packet_cross_track_px,
                   end_weight=args.packet_end_weight)
    options = {k: v for k, v in options.items() if v is not None}
    if args.joint_packet:
        from .joint_packet import PacketNoise
        packet_noise = PacketNoise(parallax=args.parallax_px, **options)
    elif options:
        parser.error("Packet parameters require --joint-packet")
    base = args.plan.resolve().parent
    sys.path[:0] = [str(base/"runtime"), str(base/"late")]
    case, = [c for c in json.loads(args.plan.read_text())["cases"] if c["dataset"] == args.dataset]
    cv2.setNumThreads(1)
    native = np.loadtxt(args.native, ndmin=2)
    source = (translation_job(args.plan, args.dataset, args.native, args.project_into)
              if args.project_into else nullcontext(np.loadtxt(args.projected, ndmin=2)))
    with source as projected:
        run(case, native, projected, args.out,
            joint=args.joint, retain_first_tilt=args.retain_first_tilt, parallax_px=args.parallax_px,
            packet_noise=packet_noise, workers=args.packet_workers, warmup=args.bias_warmup,
            update=args.bias_update, interpolation=args.gyro_interpolation,
            tilt_speed_mps=args.tilt_speed_mps,
            tilt_span_s=args.tilt_span_s if args.tilt_span_s is not None else 5.)


if __name__ == "__main__":
    main()
