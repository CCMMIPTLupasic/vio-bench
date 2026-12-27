"""Recompute the evidence in a clean extraction of the archive."""

import csv, hashlib, subprocess, sys
from pathlib import Path

if Path("FILES.sha256").is_file():
    for line in Path("FILES.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name.endswith((".npz", ".zip", ".py", ".patch")) or name.startswith(
            ("cache/", "original/")
        ):
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
for args in (
    ["audit.py", "runs.zip"],
    ["sections.py", "runs.zip"],
    ["replay_cpu.py"],
    ["direction_check.py"],
    ["smooth_head.py"],
    ["lag_check.py"],
    ["figure.py"],
):
    subprocess.run([sys.executable, *args], check=True)
with open("comparison.csv") as f:
    rows = list(csv.DictReader(f))
assert (
    len(rows)
    == len(set(r["ds"] for r in rows))
    == len(set(r["task"] for r in rows))
    == 6
)
assert all(abs(float(r["APE"]) - float(r["cpu_ape"])) < 0.0002 for r in rows)
assert all(abs(float(r["base"]) - float(r["base_cpu"])) < 0.0002 for r in rows)
print("Verified", len(rows), "routes")
