set -eu
cp complete.zip runs.zip
"$PY" fast_check.py runs.zip > checked.log
tail -10 checked.log
"$PY" note.py
"$PY" qa.py
"$PY" package.py
"$PY" upload_paths.py
echo 'ready for upload'
"$PY" check_bundle.py > verification.log 2>&1 || { tail -28 verification.log;exit 1; }
tail -17 verification.log
