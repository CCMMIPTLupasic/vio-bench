"""Generate a command for the separate Balanced checkout. Never start the GPU."""

import argparse
import json
import shlex
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

from .recording import native_check, sha, validate, write


def command(root, backend, assets, out, *, pace=True, python=sys.executable):
    root, backend, out = (Path(p).resolve() for p in (root, backend, out))
    if out.exists():
        raise FileExistsError(out)
    if not (backend / "tools/native_joint/run_online.py").is_file():
        raise ValueError("Select the checkout containing the online Balanced runner")
    rig = json.loads((root / "rig.json").read_text())
    validate(rig)
    cal = yaml.safe_load((root / "intrinsics.yaml").read_text())
    gyro = json.loads((root / "gyro.json").read_text())
    imu = root / "mav0/imu0/data.csv"
    if (
        gyro["imu_sha256"] != sha(imu)
        or gyro["time_offset_s"] != 0
        or not np.array_equal(gyro["T_imu_cam"], cal["T_imu_rect"])
        or any(rig[k] != cal[k] for k in cal if k != "camera_model")
    ):
        raise ValueError("Changed calibration, IMU clock or data")
    if gyro["imu_csv"] != str(imu):
        # A capture may have moved from the robot to another machine.
        gyro["imu_csv"] = str(imu)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            path = Path(temp) / "gyro.json"
            write(path, gyro)
            path.replace(root / "gyro.json")
    report = native_check(root, rig)
    if report["frames"] < 12:
        raise ValueError("Too few frames for the native entry")
    paths = {
        k: Path(assets[k]).expanduser().resolve(strict=True)
        for k in [
            "entry",
            "leap",
            "weights",
            "cotracker",
            "cotracker_weights",
            "superpoint",
            "superpoint_weights",
        ]
    }
    if (
        paths["entry"].name != "entry.py"
        or not paths["entry"].with_name("shared.py").is_file()
    ):
        raise ValueError("Standard RGB-D entry prepared with --reuse-depth required")
    args = [
        python,
        "-m",
        "tools.native_joint.run_online",
        "--entry",
        paths["entry"],
        "--gyro-config",
        root / "gyro.json",
        "--measurement-config",
        root / "measurement.json",
        "--profile",
        "balanced",
        "--out",
        out,
    ]
    if pace:
        args.append("--pace")
    args += [
        "--",
        "--asl",
        root,
        "--mode",
        "rgbd",
        "--z-max",
        rig["z_max"],
        "--depth-max-dt-ms",
        rig["max_depth_skew_ns"] / 1e6,
        "--depth-noise-model",
        "linear",
        "--depth-sigma-abs-m",
        rig["sigma_abs_m"],
        "--depth-sigma-rel",
        rig["sigma_rel"],
        "--depth-missing-policy",
        "error",
        "--rgbd-depth-observations",
        "tracked",
        "--output-frame",
        "imu",
        "--track-filter",
        "common",
        "--stride",
        1,
        "--seed",
        0,
        "--initial-depth-seed",
        0,
        "--cpu-threads",
        2,
        "--deterministic-ba",
        "--fp16",
        "--record-track-confidence",
        "--max-frames",
        report["frames"],
    ]
    for key, p in paths.items():
        if key != "entry":
            args += ["--" + key.replace("_", "-"), p]
    return "cd " + shlex.quote(str(backend)) + " && " + shlex.join(list(map(str, args)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("seq", "backend", "assets", "out"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--unpaced", action="store_true")
    cli.add_argument("--python", default=sys.executable)
    a = cli.parse_args()
    print(
        command(
            a.seq,
            a.backend,
            json.loads(a.assets.read_text()),
            a.out,
            pace=not a.unpaced,
            python=a.python,
        )
    )
