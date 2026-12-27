"""Recompute the evidence in an extracted copy of the archive."""

import os
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
os.chdir(here)
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")


def run(*cmd):
    subprocess.run([sys.executable, *cmd], check=True)


if __name__ == "__main__":
    run("-m", "pytest", "test_model.py", "test_more.py", "test_usage.py", "-q")
    for file in [
        "local_probe",
        "forecast",
        "direction",
        "validate_usage",
        "path_parts",
        "attitude",
        "clocks",
        "stabilized",
        "paper",
    ]:
        run(file + ".py")
