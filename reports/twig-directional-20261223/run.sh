#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLCONFIGDIR="$PWD/.mpl" XDG_CACHE_HOME="$PWD/.cache"
PY="${PY:-python3}"
mkdir -p paths
"$PY" -B observer.py
for script in clips controls asymmetry quality sensitivity convergence stats; do
    "$PY" -B -W error "$script.py"
done
"$PY" -B plot.py
"$PY" -B -m pytest -q -p no:cacheprovider test_directional.py tools/native_joint/test_joint_packet.py tools/native_joint/test_revision_model.py tools/native_joint/test_prepare_revision.py
