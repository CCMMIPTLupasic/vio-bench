from pathlib import Path
import difflib, zipfile

source = Path("../../vio-bench-m3ed-direction/tools/native_joint")
with open("TWIG-observer-vectors.patch", "w") as file:
    for old in sorted(Path("before").glob("*")) + [
        Path("before") / n for n in ("step_vectors.py", "test_step_vectors.py")
    ]:
        path = "tools/native_joint/" + old.name
        file.writelines(
            difflib.unified_diff(
                old.read_text().splitlines(True) if old.exists() else [],
                (source / old.name).read_text().splitlines(True),
                "a/" + path if old.exists() else "/dev/null",
                "b/" + path,
            )
        )
with zipfile.ZipFile("TWIG-observer-vectors.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for name in [
        "README.md",
        "protocol.md",
        "TWIG-observer-vectors.patch",
        "run.sh",
        "metrics.csv",
        "requirements.txt",
        "replay.py",
        "ape_metric.py",
        "bench.py",
        "prefix.py",
        "dense.npy",
        "prior.csv",
        "diagnostics.csv",
        "diagnose.py",
        "summary.py",
        "summary.csv",
        "prefix.log",
        "frames.log",
        "suite.log",
    ]:
        if Path(name).exists():
            z.write(name)
    for p in Path("../twig-directional-20261223/data").glob("*.npz"):
        z.write(p, "data/" + p.name, compress_type=zipfile.ZIP_STORED)
    z.writestr("tools/__init__.py", "")
    for n in (
        "__init__",
        "streaming",
        "run_online",
        "motion_bias",
        "prepare_online",
        "joint_packet",
        "short_scale",
        "packet_scale",
        "anchor_stream",
        "horizon_scale",
        "gravity_window",
        "velocity_window",
        "turn_check",
        "turn_gain",
        "gyro_tilt",
        "tilt_observer",
        "observer_motion",
        "depth_motion",
        "step_vectors",
    ):
        z.write(source / (n + ".py"), "tools/native_joint/" + n + ".py")
