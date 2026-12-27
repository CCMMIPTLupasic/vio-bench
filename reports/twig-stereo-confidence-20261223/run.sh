#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY="${PY:-python3}"
"$PY" -B -W error bench.py screen base early_stereo snr shuffle reverse quarter native
"$PY" -B -W error bench.py fresh base early_stereo quarter native
"$PY" -B -W error stats.py
"$PY" -B -W error shape_check.py
"$PY" -B -m pytest -q -p no:cacheprovider test_replay.py
