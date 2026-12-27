#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl" XDG_CACHE_HOME="$PWD/.cache"
PY="${PY:-python3}"
mkdir -p cache
for script in prepare modes evaluate trials controls diagnostics; do
    "$PY" -B -W error "$script.py"
done
"$PY" -B -m pytest -q -p no:cacheprovider test_memory.py
"$PY" -B plot.py
