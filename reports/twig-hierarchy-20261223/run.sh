#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl" XDG_CACHE_HOME="$PWD/.cache"
PY="${PY:-python3}"
mkdir -p ct labels models
unset ROUTES
"$PY" -B -m pytest -q test_model.py test_hierarchy.py tools/native_joint/test_joint_packet.py tools/native_joint/test_packet_scale.py
"$PY" -B signals.py m3ed klt-m3ed klt-ponds klt-long klt-sand klt-spot_easy klt-spot_hard
"$PY" -B collect.py
"$PY" -B fit.py
"$PY" -B variance.py
"$PY" -B experiment.py
ROUTES=m3ed,klt-ponds,klt-long,klt-sand "$PY" -B experiment.py diagnostic mean_only cov_only proportional pair_cross tile_cross
"$PY" -B controls.py
"$PY" -B window.py
"$PY" -B heldout.py
"$PY" -B prefix.py
"$PY" -B summary.py
"$PY" -B plot.py
"$PY" -B segments.py
