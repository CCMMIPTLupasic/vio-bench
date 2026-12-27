#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl" XDG_CACHE_HOME="$PWD/.cache"
PY="${PY:-python3}"
mkdir -p ct offsets
unset ROUTES
"$PY" -B -m pytest -q test_repeat.py tools/native_joint/test_joint_packet.py tools/native_joint/test_packet_scale.py
"$PY" -B long.py
"$PY" -B cache.py
"$PY" -B slope.py
"$PY" -B past.py
"$PY" -B symmetric.py
"$PY" -B experiment.py
export ROUTES=m3ed,klt-ponds,klt-long,klt-sand
"$PY" -B experiment.py further past_point past_joint past_placebo past_constant fixed agree dynamic pair_cross_past_point pair_cross_past_joint
"$PY" -B experiment.py control neutral_past_point risk_past_point pair_cross_neutral_past_point pair_cross_risk_past_point risk_point
ROUTES=klt-m3ed "$PY" -B experiment.py duplicate constant
ROUTES=m3ed "$PY" -B experiment.py future next_point next_joint symmetric_point symmetric_joint pair_cross_next_point pair_cross_symmetric_point pair_cross_symmetric_joint pair_cross_neutral_symmetric_point
"$PY" -B validate.py
"$PY" -B summary.py
"$PY" -B prefix.py
"$PY" -B plot.py
