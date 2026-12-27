from pathlib import Path
import difflib, zipfile

src = Path("../../vio-bench-m3ed-direction")
with open("TWIG-precision.patch", "w") as stream:
    for old in sorted(Path("before").glob("*")):
        relative = "tools/native_joint/" + old.name
        stream.writelines(
            difflib.unified_diff(
                old.read_text().splitlines(True),
                (src / relative).read_text().splitlines(True),
                "a/" + relative,
                "b/" + relative,
            )
        )
with zipfile.ZipFile("TWIG-precision.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for pattern in (
        "*.py",
        "*.csv",
        "windows/*/*.npz",
        "inputs/*.npz",
        "paths/*.npy",
        "run.sh",
        "requirements.txt",
        "TWIG-precision.patch",
        "README.md",
        "protocol.md",
        "clips.txt",
    ):
        for p in sorted(Path(".").glob(pattern)):
            if not p.name.endswith("_pre.csv") and p.name not in (
                "package.py",
                "windows.py",
            ):
                z.write(p)
    for name in [
        "__init__",
        "motion_bias",
        "revisions_torch",
        "uncertainty",
        "uncertainty_torch",
        "revision_model",
    ]:
        relative = "tools/native_joint/" + name + ".py"
        z.write(src / relative, relative)
    z.writestr("tools/__init__.py", "")
