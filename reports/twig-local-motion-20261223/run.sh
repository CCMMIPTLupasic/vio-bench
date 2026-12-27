#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl" XDG_CACHE_HOME="$PWD/.cache"
PY="${PY:-python3}"
"$PY" -B -W error evaluate.py
"$PY" -B -W error carry.py
"$PY" -B -m pytest -q -p no:cacheprovider test_local.py
"$PY" -B plot.py
