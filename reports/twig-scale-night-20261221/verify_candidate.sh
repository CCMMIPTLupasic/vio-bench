set -eu
"$PY" -B validate_candidate.py
cd candidate
"$PY" -B -m pytest -q -p no:cacheprovider tools/native_joint/test_{velocity_window,streaming,observer_profile,run_online,packet_scale,horizon_scale,joint_packet,scale_reference}.py
