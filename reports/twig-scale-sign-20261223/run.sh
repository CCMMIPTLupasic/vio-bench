#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY="${PY:-python3}"
"$PY" -B -W error fit.py
"$PY" -B -W error bench.py dev base base+raw base+cal quarter
"$PY" -B -W error bench.py combo quarter+cal
"$PY" -B -W error bench.py test base base+raw base+cal quarter quarter+cal
"$PY" -B -W error stats.py
"$PY" -B -W error sign_windows.py
"$PY" -B -m pytest -q -p no:cacheprovider test_sign.py
