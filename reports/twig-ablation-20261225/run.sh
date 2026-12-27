#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY=$(command -v "${PY:-python3}")
export PYTHONPATH="$PWD/observer"
if [ ! -d observer ]; then export PYTHONPATH="$PWD/../twig-velocity-20261217/observer"; fi
"$PY" -B -W error ablate.py
(cd visual && "$PY" -B -W error visual.py)
"$PY" -B -W error aggregate.py
"$PY" -B -W error audit.py
