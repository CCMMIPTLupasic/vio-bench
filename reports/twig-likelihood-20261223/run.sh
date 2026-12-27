#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl"
PY="${PY:-python3}"
mkdir -p ct labels
"$PY" -B -m pytest -q test_model.py tools/native_joint/test_joint_packet.py tools/native_joint/test_packet_scale.py
"$PY" -B signals.py m3ed klt-ponds klt-long klt-sand klt-spot_easy klt-spot_hard
"$PY" -B collect.py
"$PY" -B fit.py
"$PY" -B experiment.py
ROUTES=m3ed,klt-ponds,klt-long,klt-sand "$PY" -B experiment.py relative relative_cross relative_along relative
"$PY" -B shared.py
"$PY" -B prefix.py
"$PY" -B summary.py
"$PY" -B plot.py
