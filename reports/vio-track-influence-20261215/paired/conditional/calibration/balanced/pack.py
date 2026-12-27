from pathlib import Path
import tempfile, hashlib, subprocess, sys, zipfile, shutil

files = [
    "runs.zip",
    "base.zip",
    "n5.zip",
    "audit.py",
    "analyze_run.py",
    "style.py",
    "published.py",
    "sections.py",
    "replay_cpu.py",
    "direction_check.py",
    "smooth_head.py",
    "lag_check.py",
    "lag.csv",
    "tree-balanced.csv",
    "tree-horizon.csv",
    "figure.py",
    "recheck.py",
    "README.md",
    "balanced-horizon.patch",
    "installed.sha256",
    "tests.log",
    "comparison.csv",
    "errors.npz",
    "local.csv",
    "quarters.csv",
    "direction.csv",
    "smoothing.csv",
    "diagnostics.csv",
    "paired_cpu.csv",
    "twig-balanced-horizon.pdf",
]
include = {k: Path(k) for k in files}
for pat in ["cache/*.npz", "original/*", "01-ape.svg", "02-controls.svg", "03-lag.svg", "04-time.svg", "05-local.svg", "06-rate.svg"]:
    for f in Path(".").glob(pat):
        include[str(f)] = f
archive = "twig-balanced-horizon-sources.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    sums = []
    for name, p in include.items():
        raw = p.read_bytes()
        z.writestr(name, raw)
        sums.append(hashlib.sha256(raw).hexdigest() + "  " + name + "\n")
    z.writestr("FILES.sha256", "".join(sums))
with tempfile.TemporaryDirectory() as work:
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        z.extractall(work)
    inputs = Path(work) / "tools/native_joint"
    shutil.copytree(Path(work) / "original", inputs)
    subprocess.run(["git", "apply", "balanced-horizon.patch"], cwd=work, check=True)
    for line in Path("installed.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((Path(work) / name).read_bytes()).hexdigest() == digest
    with open("verify.log", "w") as stream:
        subprocess.run(
            [sys.executable, "recheck.py"],
            cwd=work,
            check=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    for name in (
        "comparison.csv",
        "local.csv",
        "quarters.csv",
        "diagnostics.csv",
        "direction.csv",
        "smoothing.csv",
        "lag.csv",
        "tree-balanced.csv",
        "tree-horizon.csv",
    ):
        assert (Path(work) / name).read_bytes() == Path(name).read_bytes(), name
print("Verified", len(include), "files and native patch")
