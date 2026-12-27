from pathlib import Path
import json
r=Path.home()/'vb'
for p in [r/'talk-live-v2'/'garden',r/'talk-live-v3'/'m3ed']:
 cmd=json.loads((p/'command.json').read_text())
 entry=Path(cmd[2])
 print(cmd[:5])
 for q in entry.parent.glob('*.py'):
  if q.name not in ('shared.py','late-entry.py','revision_ba.py'):continue
  for line in q.read_text().splitlines():
   if 'make_ba(' in line or "revision_ba" in line or 'revision.birth(' in line:print(q,line[:155])
