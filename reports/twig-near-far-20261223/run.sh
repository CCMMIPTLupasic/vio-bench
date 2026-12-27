#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl" XDG_CACHE_HOME="$PWD/.cache"
PY="${PY:-python3}"
unset ROUTES
mkdir -p votes ct logs
"$PY" -B depth.py
"$PY" -B aggregate.py
"$PY" -B experiment.py scores base ref fixed matched joint split repeat neg pos matched_neg matched_pos joint_neg joint_pos matched_jump joint_jump
"$PY" -B guard.py
"$PY" -B experiment.py guarded guard agree guard5 guard10 guard15 guard20 agree5 agree10 agree15 agree20 guard_neg guard_pos agree_neg agree_pos
"$PY" -B pool.py
"$PY" -B experiment.py pooled pool visual sign pool_neg pool_pos
"$PY" -B experiment.py lengths pool20 pool30
"$PY" -B spot.py
"$PY" -B lidar_eval.py
"$PY" -B summary.py
"$PY" -B -m pytest -q test_depth.py tools/native_joint/test_joint_packet.py tools/native_joint/test_packet_scale.py tools/native_joint/test_velocity_window.py
"$PY" -B plot.py
