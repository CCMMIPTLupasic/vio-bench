#!/bin/sh
set -eu
cd "$(dirname "$0")"
export FRAMES="$PWD/frames"
export VALIDATION_OUT="$PWD/runs"
cd ../twig-ct3-transfer-20261222
"${PY:-python3}" -B - <<'PY'
from pathlib import Path
src=Path('infer.py').read_text()
src=src.replace("Path('runs')","Path(os.environ['VALIDATION_OUT'])").replace('640,400','img.shape[1],img.shape[0]').replace('assert v.shape==(400,640)','assert v.ndim==2')
exec(src.split('if __name__==')[0])
run((Path(os.environ['VALIDATION_OUT']).parent/'clips.txt').read_text().split())
PY
