#!/usr/bin/env bash
set -euo pipefail
# Run from repository/archive root. The output must be new.
vio_joint_python="${VIO_JOINT_PYTHON:-python3}"
vio_joint_output="${1:-runs/joint-demo}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
"$vio_joint_python" -m tools.joint_heading.demo --out "$vio_joint_output/input.npz"
for mode in visual fixed bias bias_gain; do
  "$vio_joint_python" -m tools.joint_heading.replay \
    --input "$vio_joint_output/input.npz" \
    --config tools/joint_heading/reference.example.json \
    --mode "$mode" --out "$vio_joint_output/$mode"
done
