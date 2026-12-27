from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

src = Path("../../vio-bench-m3ed-direction")
with ZipFile("TWIG-main-scale.zip", "w", ZIP_DEFLATED) as z:
    for pattern in (
        "*.py",
        "clips.txt",
        "data/*.npz",
        "inputs/*.npz",
        "windows/*/*.npz",
        "requirements.txt",
        "protocol.md",
        "README.md",
        "observer.csv",
        "graph.csv",
        "summary.csv",
        "terra_*.csv",
        "run.sh",
    ):
        for p in sorted(Path(".").glob(pattern)):
            if p.name not in (
                "package.py",
                "frames.py",
                "coverage.py",
                "freeze.py",
                "rosario.py",
                "rays_rosario.py",
            ):
                z.write(p)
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
        "uncertainty",
        "uncertainty_torch",
        "revisions_torch",
        "revision_model",
    ):
        p = Path("tools/native_joint") / (n + ".py")
        z.write(src / p, str(p))
