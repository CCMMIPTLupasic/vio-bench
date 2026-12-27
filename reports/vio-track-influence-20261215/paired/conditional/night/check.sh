set -eu
file="$1"
for action in audit overview curves replay diagnosis attitude gravity_eval; do
  echo "$action"
  if [ "$action" = audit ]; then
    "$PY" audit.py "$file" --all >checked.log
    tail -1 checked.log
  else
    "$PY" "$action".py "$file" > "$action".log
  fi
done
"$PY" note.py
"$PY" qa.py
