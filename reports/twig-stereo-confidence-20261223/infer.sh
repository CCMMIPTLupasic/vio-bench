#!/bin/sh
set -eu
cd "$(dirname "$0")"
export FRAMES="$PWD/../twig-scale-night-20261221/frames"
export VALIDATION_OUT="$PWD/runs"
cd ../twig-ct3-transfer-20261222
"${PY:-python3}" -B - <<'PY'
from pathlib import Path
src=Path('infer.py').read_text()
assert src.count("Path('runs')")==1
exec(src.replace("Path('runs')","Path(os.environ['VALIDATION_OUT'])").split("if __name__==")[0])
run((Path(os.environ['VALIDATION_OUT']).parent/'clips.txt').read_text().split())
PY
