#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY="${PY:-python3}"
mkdir -p paths
"$PY" -B observer.py
"$PY" -B -W error graph_test.py
"$PY" -B -W error summary.py
"$PY" -B -W error masked_graph.py
"$PY" -B -m pytest -q -p no:cacheprovider test_replay.py
