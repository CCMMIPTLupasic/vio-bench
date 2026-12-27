from pathlib import Path
import tempfile, subprocess, sys, hashlib, zipfile, os, shutil

os.chdir(Path(__file__).parent)
names = [
    "README.md",
    "tests.log",
    "score.py",
    "scores.csv",
    "analyze_run.py",
    "full.py",
    "style.py",
    "verify.py",
    "figure.py",
    "bias_audit.py",
    "twig-balanced-tilt.pdf",
    "balanced-tilt.patch",
]
files = {n: Path(n) for n in names}
files["balanced-horizon.patch"] = Path("../balanced-horizon.patch")
for pattern in [
    "*-main-balanced-*.npz",
    "*-wide-balanced-*.npz",
    "records/*.npz",
    "tools/**/*.py",
    "tools/native_joint/ONLINE.md",
    "0?-*.svg",
]:
    for p in Path(".").glob(pattern):
        files[str(p)] = p
for pattern in ["*-side.csv", "*-pre.csv", "*-map.csv", "stability.csv", "probe.csv"]:
    for p in Path(".").glob(pattern):
        files["controls/" + p.name] = p
archive = "twig-balanced-tilt-sources.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    sums = []
    for name, p in files.items():
        data = p.read_bytes()
        z.writestr(name, data)
        sums.append(hashlib.sha256(data).hexdigest() + "  " + name + "\n")
    z.writestr("SHA256SUMS", "".join(sums))
with tempfile.TemporaryDirectory() as td:
    dest = Path(td)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        z.extractall(dest)
    env = {**os.environ, "PYTHONPATH": td}
    with open("archive.log", "w") as f:
        for args in [
            ["verify.py"],
            ["bias_audit.py"],
            ["figure.py"],
            ["-m", "pytest", "-q", "tools/native_joint/test_gyro_tilt.py"],
        ]:
            subprocess.run(
                [sys.executable, *args],
                cwd=td,
                env=env,
                check=True,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
    patch_dir = dest / "install"
    shutil.copytree("../original", patch_dir / "tools/native_joint")
    for name in ["balanced-horizon.patch", "balanced-tilt.patch"]:
        subprocess.run(["git", "apply", str(dest / name)], cwd=patch_dir, check=True)
    for p in (patch_dir / "tools/native_joint").iterdir():
        q = dest / "tools/native_joint" / p.name
        if q.is_file():
            assert p.read_bytes() == q.read_bytes(), p.name
print(len(files), "files verified")
