#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl" XDG_CACHE_HOME="$PWD/.cache"
PY="${PY:-python3}"
mkdir -p ct logs
unset ROUTES
"$PY" -B -m pytest -q test_state.py tools/native_joint/test_joint_packet.py tools/native_joint/test_packet_scale.py tools/native_joint/test_velocity_window.py
"$PY" -B experiment.py bank
ROUTES=klt-city "$PY" -B experiment.py extbank
"$PY" -B state.py
ROUTES=m3ed,klt-ponds,klt-long,klt-sand,klt-m3ed "$PY" -B experiment.py actual full minus plus relative motion inertial
"$PY" -B controls.py
"$PY" -B -c "from controls import one,save;save('external',one('klt-city'))"
ROUTES=m3ed,klt-ponds,klt-long,klt-sand,klt-m3ed,klt-city,klt-spot_easy,klt-spot_hard "$PY" -B experiment.py integrated live live20 live30 live_neg live_pos
export ROUTES=m3ed,klt-ponds,klt-long,klt-sand,klt-m3ed,klt-city
"$PY" -B experiment.py phases live_pool live_guard live_phase5 live_phase10 live_phase15 live_phase20
"$PY" -B experiment.py uniform live_uniform live_uniform_phase5 live_uniform_phase10 live_uniform_phase15 live_uniform_phase20
"$PY" -B summary.py
"$PY" -B prefix.py
"$PY" -B plot.py
