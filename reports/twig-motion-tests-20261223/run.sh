#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl" XDG_CACHE_HOME="$PWD/.cache"
PY="${PY:-python3}"
mkdir -p velocity
for task in pipeline cases rescue compare audit followup totals plot; do
    "$PY" -B "$task.py"
done
"$PY" -B -m pytest -q test_motion.py
