"""Read-only conversion of synchronized raw ROS images + IMU to TWIG RGB-D.

A completed recording is published only after native input validation succeeds.
There are no chassis interfaces, ROS publishers, GPU calls or network access.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import yaml

from .frames import _rigid, imu_pose_to_base
from .input import LiveInput
from .messages import push_imu_message, push_rgbd_messages, stamp_ns


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def validate(rig):
    if rig["registered_rectified_optical_z"] is not True:
        raise ValueError("Rectify and align optical Z to the image before export")
    if not all(
        isinstance(rig[k], str) and rig[k].strip()
        for k in ["imu_frame_id", "optical_frame_id", "calibration_source"]
    ):
        raise ValueError("Calibration provenance and frame IDs required")
    topics = [rig[k] for k in ("gray_topic", "depth_topic", "imu_topic")]
    if len(set(topics)) != 3 or not all(isinstance(t, str) and t for t in topics):
        raise ValueError("Three distinct sensor topics required")
    for key in ["T_imu_rect", "T_base_imu"]:
        _rigid(rig[key])
    for key in (
        "width",
        "height",
        "max_gap_ns",
        "max_frame_interval_ns",
        "max_depth_skew_ns",
    ):
        if type(rig[key]) is not int or rig[key] < int(key != "max_depth_skew_ns"):
            raise ValueError(key)
    if 2 * rig["max_depth_skew_ns"] >= rig["max_frame_interval_ns"]:
        raise ValueError("Ambiguous camera synchronization settings")
    if type(rig["imu_to_camera_ns"]) is not int:
        raise ValueError("Expected signed IMU offset, ns")
    if not (0 <= rig["cx"] < rig["width"] and 0 <= rig["cy"] < rig["height"]):
        raise ValueError("Invalid principal point")
    for key in (
        "fx",
        "fy",
        "metres_per_unit",
        "sigma_abs_m",
        "z_max",
        "gyro_density",
        "gyro_bias_sigma",
        "gyro_bias_walk",
        "rotation_floor_rad",
        "sigma_rel",
    ):
        if (
            isinstance(rig[key], bool)
            or not np.isfinite(rig[key])
            or (
                rig[key] < 0
                if key in ("sigma_rel", "rotation_floor_rad")
                else rig[key] <= 0
            )
        ):
            raise ValueError(key)
    if not 0.3 < rig["z_max"] <= 1000:
        raise ValueError("TWIG RGB-D depth range starts at 0.3 m")
    bias = np.asarray(rig["gyro_bias_rad_s"], float)
    if bias.shape != (3,) or not np.isfinite(bias).all():
        raise ValueError("Expected an explicit three-axis bias prior")


def native_check(root, rig):
    """Use the project's original CPU RGB-D loader and gyro-sidecar parser."""
    archive = (
        Path(__file__).resolve().parents[1]
        / "native_joint/reference-runtime-20261211.zip"
    )
    source = """
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,sys.argv[1]+'/runtime')
from rgbd_inputs import RGBDSequence
from imu_rotation import load_sidecar
root=Path(sys.argv[2])
config,imu,_=load_sidecar(root/'gyro.json')
assert config['imu_sha256']==hashlib.sha256(Path(config['imu_csv']).read_bytes()).hexdigest()
seq=RGBDSequence(root,**json.loads(sys.argv[3]))
seq.validate_pose_frame('imu',use_gyro=True,max_imu_gap_ms=config['max_gap_s']*1000)
result=seq.validate_all()
print(json.dumps(result))
"""
    opts = {
        "z_max": rig["z_max"],
        "sigma_abs_m": rig["sigma_abs_m"],
        "sigma_rel": rig["sigma_rel"],
        "max_dt_ms": rig["max_depth_skew_ns"] / 1e6,
        "missing_policy": "error",
        "noise_model": "linear",
    }
    data = subprocess.check_output(
        [sys.executable, "-I", "-c", source, str(archive), str(root), json.dumps(opts)],
        text=True,
    )
    return json.loads(data)


def prepare(messages, config, destination):
    """Strict one-to-one pairing in stream order. All timestamps use sensor time."""
    validate(config)
    r = config
    root = Path(destination).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".scout-") as name:
        work = Path(name) / "sequence"
        for directory in ["cam0/data", "depth0/data", "imu0"]:
            (work / "mav0" / directory).mkdir(parents=True)
        imu = work / "mav0/imu0/data.csv"
        index = work / "mav0/cam0/data.csv"
        cal = {
            k: r[k] for k in ("width", "height", "fx", "fy", "cx", "cy", "T_imu_rect")
        }
        cal["camera_model"] = "pinhole"
        (work / "intrinsics.yaml").write_text(yaml.safe_dump(cal))
        frames = []
        stream = LiveInput(
            image_shape=(r["height"], r["width"]),
            frame_capacity=8,
            imu_capacity=4096,
            max_imu_gap_ns=r["max_gap_ns"],
            max_depth_skew_ns=r["max_depth_skew_ns"],
        )
        pending = {r["gray_topic"]: deque(), r["depth_topic"]: deque()}
        stamps = deque()
        previous = None
        last_imu = None
        with imu.open("w") as log, index.open("w") as csv:
            for topic, msg in messages:
                if topic == r["imu_topic"]:
                    t = stamp_ns(msg.header) + r["imu_to_camera_ns"]
                    if last_imu is not None and t - last_imu > r["max_gap_ns"]:
                        raise ValueError("IMU gap exceeds configured support")
                    push_imu_message(
                        stream,
                        msg,
                        imu_frame_id=r["imu_frame_id"],
                        time_offset_ns=r["imu_to_camera_ns"],
                    )
                    last_imu = t
                    values = [
                        getattr(s, k)
                        for s in (msg.angular_velocity, msg.linear_acceleration)
                        for k in "xyz"
                    ]
                    log.write(
                        str(t)
                        + ","
                        + ",".join(format(x, ".17g") for x in values)
                        + "\n"
                    )
                elif topic in pending:
                    q = pending[topic]
                    if len(q) >= 8:
                        raise ValueError("Unpaired image queue overflow")
                    q.append(msg)
                    if all(pending.values()):
                        gray, depth = (p.popleft() for p in pending.values())
                        t = stamp_ns(depth.header)
                        if previous is not None and t <= previous:
                            raise ValueError("Depth clock did not advance")
                        previous = t
                        push_rgbd_messages(
                            stream,
                            gray,
                            depth,
                            optical_frame_id=r["optical_frame_id"],
                            metres_per_unit=r["metres_per_unit"],
                        )
                        stamps.append(t)
                else:
                    continue
                while (packet := stream.pop_ready()) is not None:
                    frame = packet.frame
                    t = frame.stamp_ns
                    depth_stamp = stamps.popleft()
                    if (
                        frames
                        and t - frames[-1]["image_timestamp_ns"]
                        > r["max_frame_interval_ns"]
                    ):
                        raise ValueError("Camera gap exceeds configured support")
                    image = work / f"mav0/cam0/data/{t}.png"
                    depth = work / f"mav0/depth0/data/{t}.npz"
                    if not cv2.imwrite(str(image), frame.gray):
                        raise OSError("Unable to write grayscale frame")
                    np.savez_compressed(depth, depth_m=frame.depth_m)
                    csv.write(f"{t},{image.name}\n")
                    frames.append(
                        {
                            "image_timestamp_ns": t,
                            "image": image.name,
                            "image_sha256": sha(image),
                            "depth_timestamp_ns": depth_stamp,
                            "source_depth_timestamp_ns": depth_stamp,
                            "path": str(depth.relative_to(work)),
                            "sha256": sha(depth),
                        }
                    )
        if any(pending.values()) or stamps or len(frames) < 2:
            raise ValueError(
                "Incomplete RGB-D pairing or IMU coverage at end of recording"
            )
        gyro = {
            "schema": "vio-bench.imu-sidecar.v1",
            "imu_csv": str(imu),
            "imu_sha256": sha(imu),
            "T_imu_cam": cal["T_imu_rect"],
            "gyro_mode": "estimate",
            "time_offset_s": 0,
            "gyro_density": r["gyro_density"],
            "gyro_bias_sigma": r["gyro_bias_sigma"],
            "gyro_bias_rad_s": r["gyro_bias_rad_s"],
            "noise": {"gyro_bias_walk": r["gyro_bias_walk"]},
            "rotation_floor_rad": r["rotation_floor_rad"],
            "max_gap_s": r["max_gap_ns"] * 1e-9,
            "time_status": "Input offset already applied to integer nanoseconds in CSV",
        }
        write(work / "gyro.json", gyro)
        write(
            work / "measurement.json",
            {
                "student_df": 4.0,
                "pixel_sigma_floor": 1.0,
                "packet_motion": True,
                "backtracking_steps": 12,
            },
        )
        write(work / "rig.json", r)
        write(
            work / "depth-manifest.json",
            {
                "schema": "vio-bench.rgbd.v1",
                "quantity": "optical_z",
                "units": "m",
                "registered_to": "cam0",
                "depth_time_offset_ns": 0,
                "frames": frames,
                "calibration_and_index": {
                    p: sha(work / p) for p in ("intrinsics.yaml", "mav0/cam0/data.csv")
                },
            },
        )
        report = native_check(work, r)
        gyro["imu_csv"] = str(root / "mav0/imu0/data.csv")
        write(work / "gyro.json", gyro)
        write(
            work / "preflight.json",
            {
                "native": report,
                "stream": stream.snapshot(),
                "calibration_source": r["calibration_source"],
                "max_skew_ns": max(
                    abs(f["image_timestamp_ns"] - f["depth_timestamp_ns"])
                    for f in frames
                ),
                "status": "input validated; no pose inference",
            },
        )
        if root.exists() or root.is_symlink():
            raise FileExistsError(root)
        work.rename(root)
    return report


def bag(path, rig=None, out=None):
    from rosbags.highlevel import AnyReader

    with AnyReader([Path(path)]) as source:
        if rig is None:
            return [
                {"topic": c.topic, "type": c.msgtype, "messages": c.msgcount}
                for c in source.connections
            ]
        validate(rig)
        image_types = {"sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"}
        wanted = {
            rig["gray_topic"]: image_types,
            rig["depth_topic"]: image_types,
            rig["imu_topic"]: {"sensor_msgs/msg/Imu"},
        }
        selected = [c for c in source.connections if c.topic in wanted]
        if {c.topic for c in selected} != set(wanted) or any(
            c.msgtype not in wanted[c.topic] for c in selected
        ):
            raise ValueError("Declared Image/Image/Imu topics missing or incompatible")
        messages = (
            (c.topic, source.deserialize(raw, c.msgtype))
            for c, _, raw in source.messages(connections=selected)
        )
        return prepare(messages, rig, out)


def to_body(live, rig, out):
    from scipy.spatial.transform import Rotation

    data = np.loadtxt(live, ndmin=2)
    if (
        data.shape[1] != 10
        or not np.isfinite(data).all()
        or np.any(np.diff(data[:, 0]) <= 0)
        or not np.allclose(
            np.linalg.norm(data[:, 4:8], axis=1), 1.0, atol=1.0e-4, rtol=0
        )
    ):
        raise ValueError("Expected ordered TWIG online.txt poses with trigger times")
    result = data.copy()
    for row in result:
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(row[4:8]).as_matrix()
        T[:3, 3] = row[1:4]
        B = imu_pose_to_base(T, rig["T_base_imu"])
        row[1:4] = B[:3, 3]
        row[4:8] = Rotation.from_matrix(B[:3, :3]).as_quat()
    with Path(out).open("x") as stream:
        np.savetxt(stream, result, fmt="%.17g")
    return {"poses": len(result), "frame": "base_link", "published": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    for name in ["inspect", "prepare", "body"]:
        p = sub.add_parser(name)
        p.add_argument("source", type=Path)
        if name != "inspect":
            p.add_argument("rig", type=Path)
            p.add_argument("out", type=Path)
    a = parser.parse_args()
    if a.operation == "inspect":
        result = bag(a.source)
    else:
        config = json.loads(a.rig.read_text())
        result = (bag if a.operation == "prepare" else to_body)(a.source, config, a.out)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
