#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl" XDG_CACHE_HOME="$PWD/.cache"
PY="${PY:-python3}"
mkdir -p cache
for script in prepare experiment score windows verify blend blend_report blocks; do
    "$PY" -B -W error "$script.py"
done
"$PY" -B -m pytest -W error -q -p no:cacheprovider test_regions.py
"$PY" -B plot.py
