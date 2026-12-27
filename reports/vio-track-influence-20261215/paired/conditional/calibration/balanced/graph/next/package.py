from pathlib import Path
import tempfile, subprocess, sys, zipfile, hashlib, os, shutil

os.chdir(Path(__file__).parent)
files = {
    n: Path(n)
    for n in (
        "README.md",
        "tests.log",
        "score.py",
        "scores.csv",
        "compare.py",
        "analyze_run.py",
        "run_stream.py",
        "full.py",
        "style.py",
        "verify.py",
        "figure.py",
        "bias_audit.py",
        "twig-balanced-turn.pdf",
        "balanced-turn.patch",
        "weights.csv",
        "freeze.py",
        "frozen.csv",
        "sensitive.csv",
    )
}
for pat in [
    "*-main-*.npz",
    "*-wide-*.npz",
    "records/*.npz",
    "baseline/*.npz",
    "tools/**/*.py",
    "tools/native_joint/ONLINE.md",
    "0?-*.svg",
]:
    for path in Path().glob(pat):
        files[str(path)] = path
for path in [Path("../balanced-tilt.patch"), Path("../../balanced-horizon.patch")]:
    files[path.name] = path
archive = "twig-balanced-turn-sources.zip"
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
            [
                "-m",
                "pytest",
                "-q",
                "tools/native_joint/test_gyro_tilt.py",
                "tools/native_joint/test_turn_gain.py",
            ],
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
    shutil.copytree("../../original", patch_dir / "tools/native_joint")
    shutil.copyfile(
        "../tools/native_joint/joint_packet.py",
        patch_dir / "tools/native_joint/joint_packet.py",
    )
    for name in [
        "balanced-horizon.patch",
        "balanced-tilt.patch",
        "balanced-turn.patch",
    ]:
        subprocess.run(["git", "apply", str(dest / name)], cwd=patch_dir, check=True)
    for p in (patch_dir / "tools/native_joint").iterdir():
        q = dest / "tools/native_joint" / p.name
        if q.is_file():
            assert p.read_bytes() == q.read_bytes(), p.name
print(len(files), "files verified")
