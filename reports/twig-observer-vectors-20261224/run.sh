#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY="${PY:-python3}"
mkdir -p paths
"$PY" -B -W error bench.py
"$PY" -B -W error diagnose.py
"$PY" -B -W error prefix.py
"$PY" -B -W error summary.py
