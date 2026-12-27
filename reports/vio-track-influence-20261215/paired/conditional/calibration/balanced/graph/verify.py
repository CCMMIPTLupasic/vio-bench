import os, hashlib, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

os.environ.update(
    OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1"
)
os.chdir(Path(__file__).parent)
if Path("SHA256SUMS").exists():
    for line in Path("SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        if name.endswith((".npz", ".py", ".csv", ".patch")):
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == sha, name


def run(n):
    subprocess.run([sys.executable, "score.py", "--verify", n], check=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, "garden park rosario m3ed winter summer".split()))
    print("All 24 pose streams verified")
