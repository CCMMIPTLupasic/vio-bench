from pathlib import Path
import difflib, zipfile

src = Path("../../vio-bench-m3ed-direction")
with open("TWIG-short-scale.patch", "w") as stream:
    for old in sorted(Path("before").glob("*")) + [
        Path("before") / n for n in ("short_scale.py", "test_short_scale.py")
    ]:
        relative = "tools/native_joint/" + old.name
        stream.writelines(
            difflib.unified_diff(
                old.read_text().splitlines(True) if old.exists() else [],
                (src / relative).read_text().splitlines(True),
                "a/" + relative if old.exists() else "/dev/null",
                "b/" + relative,
            )
        )
with zipfile.ZipFile("TWIG-short-scale.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for pattern in (
        "*.py",
        "*.csv",
        "windows/*/*.npz",
        "inputs/*.npz",
        "short/*.npz",
        "measurements/*.npy",
        "paths/*.npy",
        "run.sh",
        "requirements.txt",
        "TWIG-short-scale.patch",
        "README.md",
        "protocol.md",
        "clips.txt",
    ):
        for p in sorted(Path(".").glob(pattern)):
            if not p.name.endswith("_pre.csv") and p.name not in (
                "package.py",
                "windows.py",
                "extract.py",
                "validate_images.py",
            ):
                z.write(p)
    for name in [
        "__init__",
        "motion_bias",
        "revisions_torch",
        "uncertainty",
        "uncertainty_torch",
        "revision_model",
        "short_scale",
    ]:
        relative = "tools/native_joint/" + name + ".py"
        z.write(src / relative, relative)
    z.writestr("tools/__init__.py", "")
