from pathlib import Path
import hashlib, sys, subprocess, csv, os
from concurrent.futures import ThreadPoolExecutor

os.chdir(Path(__file__).parent)
os.environ.update(
    OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1"
)
if Path("SHA256SUMS").is_file():
    for line in Path("SHA256SUMS").read_text().splitlines():
        key, name = line.split("  ", 1)
        if name.endswith((".py", ".npz", ".csv", ".patch")):
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == key, name


def rerun(n):
    subprocess.run([sys.executable, "compare.py", n, "--verify"], check=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(rerun, "garden park rosario m3ed winter summer".split()))
    subprocess.run([sys.executable, "bias_audit.py"], check=True)
    subprocess.run([sys.executable, "figure.py"], check=True)
    print("Verified 36 streams")
