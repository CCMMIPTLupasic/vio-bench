#!/bin/sh
set -eu
"$PY" -B -W error windows.py
"$PY" -B -W error extract.py test
"$PY" -B -W error fit.py
"$PY" -B -W error bench.py test base base+raw base+cal quarter quarter+cal
