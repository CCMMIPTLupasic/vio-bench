#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY="${PY:-python3}"
for script in rolling controls production totals; do
    "$PY" -B -W error "$script.py"
done
"$PY" -B -m pytest -q -p no:cacheprovider test_replay.py
