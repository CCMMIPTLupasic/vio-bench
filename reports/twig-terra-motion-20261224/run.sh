#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY="${PY:-python3}"
"$PY" -B -W error trial.py
"$PY" -B -W error trial.py test
"$PY" -B -W error score.py
"$PY" -B -W error transfer.py
"$PY" -B -W error full_control.py
"$PY" -B -W error -m pytest -q -p no:cacheprovider test_replay.py tools/native_joint/test_depth_motion.py
