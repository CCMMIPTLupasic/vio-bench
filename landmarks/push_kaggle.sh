#!/usr/bin/env bash
# Push the far-landmarks E0+E1 kernel to Kaggle (CPU, internet on, private), code via the vio-bench-code snapshot dataset.
#   MODE=smoke bash landmarks/push_kaggle.sh      # 60 s of garden_small, 3 cameras
#   MODE=full  bash landmarks/push_kaggle.sh      # garden_small, park, campus_small x d435, picam, t265
#   MODE=full ONLY=park_2023-07-31/d435,park_2023-07-31/t265 bash landmarks/push_kaggle.sh   # rerun some jobs
#   DS_NAME=fieldsafe MODE=smoke|full bash landmarks/push_kaggle.sh   # FieldSAFE: example bag | static session #1
# Status / results:  kaggle kernels status <user>/fl-e0e1 ; kaggle kernels output <user>/fl-e0e1 -p results/fl/<run>
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=${MODE:-smoke}
USER_NAME=${KAGGLE_USERNAME:-$(kaggle config view | sed -n 's/^- username: //p')}
[ -n "$USER_NAME" ] || { echo "kaggle username unknown (set KAGGLE_USERNAME)"; exit 1; }
DS="vio-bench-code"; KN=fl-e0e1
STAGE=$(mktemp -d); KSTAGE=$(mktemp -d)
trap 'rm -rf "$STAGE" "$KSTAGE"' EXIT
{ git ls-files -co --exclude-standard; ls landmarks/*.py landmarks/calib/*.yaml; } | sort -u \
  | grep -Ev '^(data|results|report|docs)/|\.(mp4|gif|pdf|png|bag|zip)$|\.DS_Store$' \
  | tar -czf "$STAGE/vio-bench-code.tar.gz" -T -
echo "code snapshot: $(du -h "$STAGE/vio-bench-code.tar.gz" | cut -f1)"
cat > "$STAGE/dataset-metadata.json" <<EOF
{"title": "$DS", "id": "$USER_NAME/$DS", "licenses": [{"name": "other"}]}
EOF
kaggle datasets version -p "$STAGE" -m "far-landmarks $(git rev-parse --short HEAD)+wip $(date +%F_%H%M)" -q
for _ in $(seq 60); do [ "$(kaggle datasets status "$USER_NAME/$DS" 2>/dev/null)" = "ready" ] && break; sleep 5; done
{ echo "import os; os.environ['FL_MODE'] = '$MODE'; os.environ['FL_ONLY'] = '${ONLY:-}'; os.environ['FL_DS'] = '${DS_NAME:-rover}'"; cat landmarks/kaggle_e0e1.py; } > "$KSTAGE/kaggle_e0e1.py"
cat > "$KSTAGE/kernel-metadata.json" <<EOF
{"id": "$USER_NAME/$KN", "title": "$KN", "code_file": "kaggle_e0e1.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": false, "enable_internet": true,
 "dataset_sources": ["$USER_NAME/$DS", "$USER_NAME/clearml-creds"], "kernel_sources": [], "competition_sources": []}
EOF
kaggle kernels push -p "$KSTAGE"
echo "pushed ($MODE): https://www.kaggle.com/code/$USER_NAME/$KN"
