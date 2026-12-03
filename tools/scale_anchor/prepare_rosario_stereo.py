"""Prepare the exact Rosario sequence03 exposures of the archived LK run.

Input is the public sequence03.tar.gz or the directory containing the project's
asl/mav0 (unrectified) tree. Both use the public calibration03.yaml. LK_DIR
contains depth-manifest.json, intrinsics.yaml and mav0/cam0/data.csv.
The project ASL source is ClearML dataset 922bddffbf2b4367931547d7145e1d0f.
Public sequence03.tar.gz MD5 is 289d508c1a6e851864a6d0d9906772ad.
Raw files and published checksum:
https://robot.cifasis-conicet.gov.ar/index.php/P%C3%A1gina_principal
Official raw gyro columns, units, offsets and equidistant timestamp rule:
https://github.com/CIFASIS/dataset-processing/blob/69e6393dc28c215aec6b78f0521b397415b2d5cb/create_bagfile.py
"""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np
import yaml


def time_ns(stamp):
    sec, frac = stamp.split(".")
    return int(sec) * 10**9 + int(frac.ljust(9, "0"))


def camera_matrix(values):
    fx, fy, cx, cy = values
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def calibration_maps(public, archived):
    relative = np.asarray(public["cam1"]["T_cn_cnm1"])
    # The published stereo matrix is rounded. Project its rotation onto SO(3).
    u, _, vt = np.linalg.svd(relative[:3, :3])
    rotation = u @ vt
    center = -rotation.T @ relative[:3, 3]
    left_old = np.asarray(archived["R_rect_cam0"])
    baseline_axis = left_old @ center / np.linalg.norm(center)
    target = np.array([1.0, 0.0, 0.0])
    axis = np.cross(baseline_axis, target)
    angle = np.arctan2(np.linalg.norm(axis), baseline_axis @ target)
    adjust = (
        cv2.Rodrigues(axis * angle / np.linalg.norm(axis))[0] if angle else np.eye(3)
    )
    left = adjust @ left_old
    right = left @ rotation.T
    keys = ("fx", "fy", "cx", "cy")

    def maps(cam, rot):
        return cv2.initUndistortRectifyMap(
            camera_matrix(cam["intrinsics"]),
            np.asarray(cam["distortion_coeffs"]),
            rot,
            camera_matrix([archived[k] for k in keys]),
            tuple(cam["resolution"]),
            cv2.CV_16SC2,
        )

    transforms = {
        "left": maps(public["cam0"], left),
        "right": maps(public["cam1"], right),
    }
    transform = np.linalg.inv(archived["T_imu_rect"])
    transform[:3, :] = adjust @ transform[:3, :]
    baseline = float(np.linalg.norm(center))
    np.testing.assert_allclose(left @ center, [baseline, 0, 0], atol=1e-10)
    np.testing.assert_allclose(right @ rotation, left, atol=1e-10)
    sensor = {k: archived[k] for k in keys}
    sensor.update(baseline_m=baseline, T_camera_output=transform.tolist())
    geometry = {
        "explicit_baseline_m": baseline,
        "archived_baseline_m": archived["baseline_m"],
        "left_rotation_adjustment_deg": float(np.degrees(angle)),
        "old_vs_explicit_relative_rotation_deg": float(
            np.degrees(
                np.linalg.norm(
                    cv2.Rodrigues(
                        left_old @ rotation.T @ np.array(archived["R_rect_cam1"]).T
                    )[0]
                )
            )
        ),
        "rectified_baseline_xyz_m": (left @ center).tolist(),
        "nominal_disparity_bias_px": 0.0,
    }
    rect_rotations = ((left_old, np.asarray(archived["R_rect_cam1"])), (left, right))
    return sensor, transforms, maps(public["cam0"], left_old), geometry, rect_rotations


def raw_records(source, wanted):
    with tarfile.open(source, "r|gz") as archive:
        for member in archive:
            path = Path(member.name)
            if member.name == "sequence03/imu.log":
                yield "gyro_raw", None, archive.extractfile(member).read()
            elif path.parent.as_posix() == "sequence03/zed" and path.suffix == ".png":
                side, stamp = path.stem.split("_")
                ns = time_ns(stamp)
                if ns in wanted:
                    yield side, ns, archive.extractfile(member).read()


def asl_records(source, wanted):
    mav = next(
        (
            p
            for p in (source, source / "mav0", source / "asl/mav0")
            if (p / "imu0/data.csv").is_file()
        ),
        None,
    )
    if mav is None:
        raise ValueError(f"{source} must contain the original ASL mav0 directory")
    yield "gyro_asl", None, (mav / "imu0/data.csv").read_bytes()
    for side, cam in (("left", "cam0"), ("right", "cam1")):
        for ns in sorted(wanted):
            yield side, ns, (mav / cam / "data" / f"{ns}.png").read_bytes()


def write_gyro(kind, data, public, sensor, destination):
    if kind == "gyro_asl":
        rows = np.loadtxt(io.BytesIO(data), delimiter=",")
        t = rows[:, 0] * 1e-9
        velocity = rows[:, 1:4]
        method = "project ASL IMU timestamps and angular velocities in rad/s"
    else:
        # Raw rows contain "timestamp IMU:  gx gy gz ax ay az". loadtxt
        # collapses the doubled space that CIFASIS splits as an empty field.
        rows = np.loadtxt(io.BytesIO(data), usecols=(0, 2, 3, 4))
        stamps = [
            time_ns(line.split()[0].decode())
            for line in data.splitlines()
            if line.strip()
        ]
        # CIFASIS create_bagfile.py --eqdistant_imu, with integer nanosecond interval.
        period_ns = (stamps[-1] - stamps[0]) // (len(stamps) - 1)
        t = (stamps[0] + np.arange(len(stamps), dtype=np.int64) * period_ns) * 1e-9
        velocity = np.deg2rad(rows[:, 1:4] - public["imu"]["gyro_offset"])
        method = "CIFASIS gyro_offset subtracted from deg/s and equidistant timestamps"
    rates = velocity @ np.asarray(sensor["T_camera_output"])[:3, :3].T
    if not np.isfinite(rates).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Invalid gyro measurements or non-increasing timestamps")
    np.savetxt(
        destination,
        np.column_stack((t, rates)),
        fmt="%.9f",
        delimiter=",",
        header="unix_s,wx_rad_s,wy_rad_s,wz_rad_s",
    )
    return {
        "samples": len(t),
        "first_unix_s": t[0],
        "last_unix_s": t[-1],
        "method": method,
    }


def epipolar_audit(samples, public, sensor, rotations):
    """Compare vertical error for identical mutual SIFT features under both calibrations."""
    detector, matcher = cv2.SIFT_create(1500), cv2.BFMatcher()
    intrinsics = [np.array(public[f"cam{i}"]["intrinsics"]) for i in range(2)]
    out_k = camera_matrix([sensor[k] for k in ("fx", "fy", "cx", "cy")])
    error = [[], []]
    for pair in samples.values():
        ((kl, dl), (kr, dr)) = [
            detector.detectAndCompute(pair[side], None) for side in ("left", "right")
        ]
        if dl is None or dr is None or min(len(dl), len(dr)) < 2:
            continue

        def nearest_ratio(a, b):
            return {
                (m.queryIdx, m.trainIdx)
                for m, n in matcher.knnMatch(a, b, k=2)
                if m.distance < 0.7 * n.distance
            }

        pairs = sorted(
            nearest_ratio(dl, dr) & {(b, a) for a, b in nearest_ratio(dr, dl)}
        )
        if not pairs:
            continue
        coords = [
            np.array([kp[match[i]].pt for match in pairs], dtype=float)
            for i, kp in enumerate((kl, kr))
        ]
        diffs = []
        for rot in rotations:
            x = [
                cv2.undistortPoints(
                    coords[i][:, None],
                    camera_matrix(intrinsics[i]),
                    np.asarray(public[f"cam{i}"]["distortion_coeffs"]),
                    R=rot[i],
                    P=out_k,
                ).reshape(-1, 2)
                for i in range(2)
            ]
            diffs.append(x[0] - x[1])
        keep = np.logical_and.reduce(
            [(d[:, 0] > 0) & (d[:, 0] < 100) & (abs(d[:, 1]) < 10) for d in diffs]
        )
        for result, d in zip(error, diffs):
            result.extend(d[keep, 1])
    return {
        "pairs_sampled": len(samples),
        "common_mutual_ratio_matches": len(error[0]),
        "filter": "mutual SIFT ratio 0.7, both geometries disparity (0,100) and |dy| < 10 px",
        **{
            name: {
                "median_abs_dy_px": float(np.median(np.abs(e))),
                "p90_abs_dy_px": float(np.percentile(np.abs(e), 90)),
            }
            for name, e in zip(("archived", "explicit"), error)
            if e
        },
    }


def prepare(source, calib, lk_dir, out):
    public = yaml.safe_load(calib.read_text())
    archived = yaml.safe_load((lk_dir / "intrinsics.yaml").read_text())
    manifest = json.loads((lk_dir / "depth-manifest.json").read_text())
    wanted = {
        int(s.split(",")[0])
        for s in (lk_dir / "mav0/cam0/data.csv").read_text().splitlines()
        if s.strip() and not s.startswith("#")
    }
    hashes = {f["image_timestamp_ns"]: f["image_sha256"] for f in manifest["frames"]}
    if wanted != set(hashes) or len(wanted) != 1030:
        raise ValueError("Unexpected archived sequence03 camera index")
    sensor, maps, original, geometry, rotations = calibration_maps(public, archived)
    samples = {
        int(ns): {}
        for ns in np.asarray(sorted(wanted))[
            np.linspace(0, len(wanted) - 1, 17, dtype=int)
        ]
    }
    records = (
        asl_records(source, wanted) if source.is_dir() else raw_records(source, wanted)
    )
    seen = {"left": set(), "right": set()}
    for side in seen:
        (out / side).mkdir(parents=True, exist_ok=True)
    matches = 0
    gyro = None
    for side, ns, data in records:
        if side.startswith("gyro_"):
            gyro = write_gyro(side, data, public, sensor, out / "gyro.csv")
            continue
        if ns in seen[side]:
            raise ValueError(f"Duplicate {side} exposure {ns}")
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Invalid source image at {ns}")
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if (
            image.shape != (archived["height"], archived["width"])
            or image.dtype != np.uint8
        ):
            raise ValueError(f"Unexpected source image format at {ns}")
        if ns in samples:
            samples[ns][side] = image
        if side == "left":
            legacy = cv2.remap(image, *original, cv2.INTER_LINEAR)
            encoded = cv2.imencode(".png", legacy)[1]
            matches += hashlib.sha256(encoded).hexdigest() == hashes[ns]
        rect = cv2.remap(image, *maps[side], cv2.INTER_LINEAR)
        if not cv2.imwrite(str(out / side / f"{ns}.png"), rect):
            raise OSError(f"Cannot write {side} {ns}")
        seen[side].add(ns)
    if seen["left"] != wanted or seen["right"] != wanted or gyro is None:
        raise ValueError("Incomplete source archive or stream")
    (out / "intrinsics.yaml").write_text(yaml.safe_dump(sensor, sort_keys=False))
    input_hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in (
            ("calibration03.yaml", calib),
            ("archived_intrinsics.yaml", lk_dir / "intrinsics.yaml"),
            ("archived_cam0_data.csv", lk_dir / "mav0/cam0/data.csv"),
            ("archived_depth_manifest.json", lk_dir / "depth-manifest.json"),
        )
    }
    result = {
        "source": str(source),
        "input_sha256": input_hashes,
        "opencv": cv2.__version__,
        "pairs": len(wanted),
        "legacy_left_png_hash_matches": matches,
        "geometry": geometry,
        "gyro": gyro,
        "epipolar_audit": epipolar_audit(samples, public, sensor, rotations),
    }
    (out / "preparation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "calibration03", "lk_dir", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    prepare(args.source, args.calibration03, args.lk_dir, args.output)
