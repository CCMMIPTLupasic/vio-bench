#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl" XDG_CACHE_HOME="$PWD/.cache"
PY="${PY:-python3}"
mkdir -p bank
for task in prepare evaluate memory gaps; do
    "$PY" -B -W error "$task.py"
done
"$PY" -B plot.py
"$PY" -B -m pytest -q -p no:cacheprovider test_impulse.py
