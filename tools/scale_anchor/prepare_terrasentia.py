"""Prepare Four Rows from ClearML dataset 61aff796051746f6a7c618e121908414.

Usage: python prepare_terrasentia.py /path/to/dataset/prepared /path/to/output
Both rectified cameras are already grayscale at 832 x 468. The transforms
below were read from /tf_static in ts_2022_09_06_12h37m11s_four_rows.bag.
"""

import argparse
import csv
import hashlib
import itertools
import shutil
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

IMU_SHA256 = "50ee6972cf809874a7b255fca977810cd5a5bb73e2eb7f2301b90a83d0c93c02"
GRID_SHA256 = "05cf2ad2ac9cf4f692954ff604dc681b705d07fb95def4c03c4418711e9dd8b0"


def transform(translation, quaternion_xyzw):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(quaternion_xyzw).as_matrix()
    matrix[:3, 3] = translation
    return matrix


def prepare(prepared, output):
    mav = prepared / "mav0"
    camera_grids = []
    for cam in ("cam0", "cam1"):
        with (mav / cam / "data.csv").open() as source:
            camera_grids.append(
                [
                    (int(row[0]), row[1].strip())
                    for row in csv.reader(source)
                    if row and row[0].strip().isdigit()
                ]
            )
    grid = camera_grids[0]
    if (
        grid != camera_grids[1]
        or len(grid) != 3598
        or any(name != f"{ns}.png" for ns, name in grid)
        or any(a[0] >= b[0] for a, b in itertools.pairwise(grid))
    ):
        raise ValueError("Expected the archived, synchronized 3,598-pair grid")
    grid_file = mav / "cam0/data.csv"
    if hashlib.sha256(grid_file.read_bytes()).hexdigest() != GRID_SHA256:
        raise ValueError("Camera timestamps differ from the Four Rows benchmark")
    imu_file = mav / "imu0/data.csv"
    if hashlib.sha256(imu_file.read_bytes()).hexdigest() != IMU_SHA256:
        raise ValueError("IMU differs from the Four Rows benchmark")

    # The common parent of these two transforms is zed2_left_camera_frame.
    left_from_optical = transform(
        [-0.01, 0, 0], [0.5, -0.4999999999999999, 0.5, -0.5000000000000001]
    )
    left_from_imu = transform(
        [-0.0020000000949949026, -0.023000003769993782, 0.0002200000308221206],
        [
            -0.0009765625,
            0.0014699212042614818,
            -0.004281171597540379,
            0.9999892711639404,
        ],
    )
    optical_from_imu = np.linalg.inv(left_from_optical) @ left_from_imu
    calib = yaml.safe_load((prepared / "intrinsics.yaml").read_text())
    keys = (
        "width",
        "height",
        "fx",
        "fy",
        "cx",
        "cy",
        "baseline_m",
        "camera_frame",
        "calibration_source",
    )
    calib = {k: calib[k] for k in keys}
    calib.update(
        T_camera_output=np.eye(4).tolist(),
        T_camera_imu=optical_from_imu.tolist(),
        gyro_frame="zed2_left_camera_optical_frame",
        gyro_source="ZED2 IMU; axes rotated via recorded /tf_static",
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "intrinsics.yaml").write_text(yaml.safe_dump(calib, sort_keys=False))
    imu = np.loadtxt(imu_file, delimiter=",", usecols=(0, 1, 2, 3))
    if len(imu) != 71964 or np.any(np.diff(imu[:, 0]) <= 0):
        raise ValueError("Expected 71,964 strictly ordered ZED2 gyroscope samples")
    gyro = np.column_stack((imu[:, 0] * 1e-9, imu[:, 1:] @ optical_from_imu[:3, :3].T))
    np.savetxt(
        output / "gyro.csv",
        gyro,
        header="time,wx,wy,wz",
        comments="#",
        delimiter=",",
        fmt="%.10f",
    )
    for cam, side in (("cam0", "left"), ("cam1", "right")):
        destination = output / side
        destination.mkdir(exist_ok=True)
        for _, name in grid:
            shutil.copyfile(mav / cam / "data" / name, destination / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.prepared, args.output)
