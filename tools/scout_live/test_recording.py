import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from .recording import bag, native_check, prepare, to_body, validate
from .test_messages import header, msg


def rig():
    return {
        "registered_rectified_optical_z": True,
        "calibration_source": "synthetic only",
        "gray_topic": "/cam",
        "depth_topic": "/depth",
        "imu_topic": "/imu",
        "optical_frame_id": "optical",
        "imu_frame_id": "imu",
        "imu_to_camera_ns": 1_000_000,
        "max_gap_ns": 12_000_000,
        "max_frame_interval_ns": 60_000_000,
        "max_depth_skew_ns": 2_000_000,
        "metres_per_unit": 0.001,
        "width": 16,
        "height": 12,
        "fx": 12.0,
        "fy": 12.0,
        "cx": 7.5,
        "cy": 5.5,
        "T_imu_rect": np.eye(4).tolist(),
        "T_base_imu": np.eye(4).tolist(),
        "sigma_abs_m": 0.03,
        "sigma_rel": 0.02,
        "z_max": 8.0,
        "gyro_density": 0.005,
        "gyro_bias_rad_s": [0, 0, 0],
        "gyro_bias_sigma": 0.003,
        "gyro_bias_walk": 0.0003,
        "rotation_floor_rad": 0.003,
    }


def stream():
    for k in range(22):
        t = 1_700_000_000_000_000_000 + 10_000_000 * k
        yield (
            "/imu",
            NS(
                header=header(t - 1_000_000, "imu"),
                angular_velocity=NS(x=0.1, y=0.2, z=0.3),
                linear_acceleration=NS(x=0.0, y=0.0, z=9.81),
            ),
        )
        if k in (1, 6, 11, 16):
            image = msg(np.full((12, 16), k, np.uint8), "mono8")
            depth = msg(np.full((12, 16), 1800, np.uint16), "16UC1")
            image.header = header(t + 2_000_000, "optical")
            depth.header = header(t + 3_000_000, "optical")
            yield "/cam", image
            yield "/depth", depth


def test_loader_real_archive(tmp_path):
    root = tmp_path / "seq"
    a = prepare(stream(), rig(), root)
    assert a["frames_with_valid_priors"] == 4 and a["max_abs_dt_ms"] == 1
    assert native_check(root, rig()) == a
    t = np.loadtxt(root / "mav0/imu0/data.csv", delimiter=",")
    assert len(t) == 22 and t[0, 0] == 1.7e18
    assert json.loads((root / "gyro.json").read_text())["time_offset_s"] == 0
    z = np.load(next((root / "mav0/depth0/data").glob("*.npz")))
    np.testing.assert_allclose(z["depth_m"], 1.8)
    with pytest.raises(FileExistsError):
        prepare(stream(), rig(), root)


@pytest.mark.parametrize("compressed", [False, True])
def test_bag_round_trip(tmp_path, compressed):
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore

    from .test_compressed import encode

    ts = get_typestore(Stores.ROS2_HUMBLE)
    obj = ts.types
    src = tmp_path / "testbag"
    image_type = "CompressedImage" if compressed else "Image"
    with Writer(src) as w:
        topics = {
            k: w.add_connection(
                k,
                "sensor_msgs/msg/" + ("Imu" if k == "/imu" else image_type),
                typestore=ts,
            )
            for k in ["/cam", "/depth", "/imu"]
        }
        for topic, item in stream():
            s = item.header.stamp
            tm = obj["builtin_interfaces/msg/Time"](s.sec, s.nanosec)
            h = obj["std_msgs/msg/Header"](tm, item.header.frame_id)
            cls = obj[topics[topic].msgtype]
            if topic == "/imu":
                vector = obj["geometry_msgs/msg/Vector3"]
                q = obj["geometry_msgs/msg/Quaternion"](0.0, 0.0, 0.0, 1.0)
                m = cls(
                    h,
                    q,
                    np.zeros(9),
                    vector(0.1, 0.2, 0.3),
                    np.zeros(9),
                    vector(0.0, 0.0, 9.81),
                    np.zeros(9),
                )
            elif compressed:
                depth = topic == "/depth"
                array = np.frombuffer(item.data, np.uint16 if depth else np.uint8)
                encoded = encode(
                    array.reshape(item.height, item.width),
                    "16UC1; compressedDepth" if depth else "mono8; jpeg compressed",
                    ".png" if depth else ".jpg",
                    bytes(12) if depth else b"",
                )
                m = cls(h, encoded.format, np.frombuffer(encoded.data, np.uint8))
            else:
                m = cls(
                    h,
                    item.height,
                    item.width,
                    item.encoding,
                    0,
                    item.step,
                    np.frombuffer(item.data, np.uint8),
                )
            w.write(
                topics[topic],
                s.sec * 10**9 + s.nanosec,
                ts.serialize_cdr(m, m.__msgtype__),
            )
    assert sum(c["messages"] for c in bag(src)) == 30
    assert bag(src, rig(), tmp_path / "ready")["frames_with_valid_priors"] == 4
    with pytest.raises(ValueError, match="missing"):
        bag(src, dict(rig(), depth_topic="/other"), tmp_path / "missing")


@pytest.mark.parametrize(
    "bad",
    [
        {"registered_rectified_optical_z": False},
        {"metres_per_unit": 0},
        {"T_imu_rect": np.zeros((4, 4)).tolist()},
        {"imu_to_camera_ns": 0.02},
        {"gyro_bias_walk": -0.1},
    ],
)
def test_bad_rig(bad):
    with pytest.raises(ValueError):
        validate(dict(rig(), **bad))


def test_no_truncated_capture(tmp_path):
    root = tmp_path / "bad"
    with pytest.raises(ValueError, match="Incomplete"):
        prepare(list(stream())[:-5], rig(), root)
    assert not root.exists()


def test_pose_output_preserves_times_and_lever(tmp_path):
    data = np.array(
        [[10, 1, 2, 3, 0, 0, 0, 1, 17, 45], [11, 2, 2, 3, 0, 0, 0, 1, 18, 46]]
    )
    np.savetxt(tmp_path / "online", data)
    config = rig()
    config["T_base_imu"][0][3] = 0.4
    to_body(tmp_path / "online", config, tmp_path / "body")
    result = np.loadtxt(tmp_path / "body")
    np.testing.assert_allclose(result[:, 1], [0.6, 1.6])
    np.testing.assert_allclose(result[:, [0, 8, 9]], data[:, [0, 8, 9]])


def test_watchdog_latches_and_distinguishes_startup():
    from .input import StreamFault
    from .watchdog import Watchdog

    w = Watchdog(
        0,
        imu_timeout_ns=10,
        frame_timeout_ns=20,
        output_timeout_ns=25,
        startup_timeout_ns=60,
    )
    for t in (10, 20, 30):
        assert w.poll(t, "imu") == "starting"
        w.poll(t, "frame")
    assert w.poll(30, "pose") == "receiving"
    for t in (40, 50):
        w.poll(t, "imu")
        w.poll(t, "frame")
    with pytest.raises(StreamFault, match="pose"):
        w.poll(56, "pose")
    with pytest.raises(StreamFault):
        w.poll(57, "imu")


def test_generate_command_for_relocated_bag(tmp_path):
    from .messages import stamp_ns
    from .replay import command

    def repeat():
        for i in range(4):
            for topic, item in stream():
                item.header = header(
                    stamp_ns(item.header) + 220_000_000 * i, item.header.frame_id
                )
                yield topic, item

    config = rig()
    config["max_frame_interval_ns"] = 80_000_000
    prepare(repeat(), config, tmp_path / "old")
    seq = tmp_path / "relocated"
    (tmp_path / "old").rename(seq)
    (tmp_path / "tools/native_joint").mkdir(parents=True)
    (tmp_path / "tools/native_joint/run_online.py").touch()
    for name in ["entry.py", "shared.py", "weights"]:
        (tmp_path / name).touch()
    assets = {
        "entry": tmp_path / "entry.py",
        "leap": tmp_path,
        "weights": tmp_path / "weights",
        "superpoint": tmp_path,
        "superpoint_weights": tmp_path / "weights",
        "cotracker": tmp_path,
        "cotracker_weights": tmp_path / "weights",
    }
    cmd = command(seq, tmp_path, assets, tmp_path / "out")
    assert "--profile balanced" in cmd and "--depth-noise-model linear" in cmd
    assert "--right" not in cmd and "--pace" in cmd and "--max-frames 16" in cmd
    assert json.loads((seq / "gyro.json").read_text())["imu_csv"] == str(
        seq.resolve() / "mav0/imu0/data.csv"
    )
