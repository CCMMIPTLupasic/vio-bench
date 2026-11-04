#!/usr/bin/env bash
# Push the DBA-Fusion experiment to Kaggle (private dataset with a code snapshot + private GPU script kernel).
#   bash methods/dbafusion/kaggle/push_kaggle.sh            # upload code snapshot (new dataset version) + push/run the kernel
#   EXTRA_DATASETS='"<user>/vio-bench-dbaf-cache"' bash ...  # extra inputs (build cache: gtsam tarball, wheels, droid.pth)
#   KN=vio-bench-ffinit CODE=methods/ff_init/kaggle_ffinit.py bash methods/dbafusion/kaggle/push_kaggle.sh   # another kernel
#   GPU=0 KN=vio-bench-orbslam3 CODE=methods/orbslam3/kaggle_orbslam3.py bash ...   # CPU-only kernel (no GPU quota)
# Needs Kaggle CLI auth (~/.kaggle/access_token or kaggle.json) and a phone-verified Kaggle account (GPU + internet).
# Status / results:
#   kaggle kernels status  <user>/vio-bench-dbaf
#   kaggle kernels output  <user>/vio-bench-dbaf -p results/kaggle/<run>
# The code snapshot is the working tree (uncommitted changes included) minus data/, results/, report/, docs/ and media.
set -euo pipefail
cd "$(dirname "$0")/../../.."
USER_NAME=${KAGGLE_USERNAME:-$(kaggle config view | sed -n 's/^- username: //p')}
[ -n "$USER_NAME" ] || { echo "kaggle username unknown (set KAGGLE_USERNAME)"; exit 1; }
DS="vio-bench-code"; KN=${KN:-vio-bench-dbaf}; CODE=${CODE:-methods/dbafusion/kaggle/kaggle_run.py}
STAGE=$(mktemp -d); KSTAGE=$(mktemp -d)
trap 'rm -rf "$STAGE" "$KSTAGE"' EXIT

git ls-files -co --exclude-standard \
  | grep -Ev '^(data|results|report|docs)/|\.(mp4|gif|pdf|png|bag|zip)$|\.DS_Store$' \
  | tar -czf "$STAGE/vio-bench-code.tar.gz" -T -
echo "code snapshot: $(du -h "$STAGE/vio-bench-code.tar.gz" | cut -f1)"
cat > "$STAGE/dataset-metadata.json" <<EOF
{"title": "$DS", "id": "$USER_NAME/$DS", "licenses": [{"name": "other"}]}
EOF
if kaggle datasets status "$USER_NAME/$DS" >/dev/null 2>&1; then
  kaggle datasets version -p "$STAGE" -m "snapshot $(git rev-parse --short HEAD)+wip $(date +%F_%H%M)" -q
else
  kaggle datasets create -p "$STAGE" -q
fi
# wait until the new dataset version is ready, otherwise the kernel may mount the previous one
for _ in $(seq 60); do [ "$(kaggle datasets status "$USER_NAME/$DS" 2>/dev/null)" = "ready" ] && break; sleep 5; done

if [ "${GPU:-1}" = 0 ]; then GPU_JSON=false; SHAPE_JSON=""; else GPU_JSON=true; SHAPE_JSON=' "machine_shape": "NvidiaTeslaT4",'; fi
cp "$CODE" "$KSTAGE/"
cat > "$KSTAGE/kernel-metadata.json" <<EOF
{"id": "$USER_NAME/$KN", "title": "$KN", "code_file": "$(basename "$CODE")", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": $GPU_JSON, "enable_internet": true,$SHAPE_JSON
 "dataset_sources": ["$USER_NAME/$DS", "$USER_NAME/clearml-creds"${EXTRA_DATASETS:+, $EXTRA_DATASETS}], "kernel_sources": ${KAGGLE_KERNEL_SOURCES:-[]}, "competition_sources": []}
EOF
kaggle kernels push -p "$KSTAGE"
echo "pushed: https://www.kaggle.com/code/$USER_NAME/$KN"
