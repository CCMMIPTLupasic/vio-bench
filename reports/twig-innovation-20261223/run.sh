#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLCONFIGDIR="$PWD/.mpl" XDG_CACHE_HOME="$PWD/.cache"
PY="${PY:-python3}"
for script in innovation evaluate diagnose depth_control temper transfer; do
    "$PY" -B -W error "$script.py"
done
"$PY" -B -m pytest -q -p no:cacheprovider test_innovation.py
"$PY" -B plot.py
