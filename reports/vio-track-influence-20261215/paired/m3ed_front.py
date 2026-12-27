from pathlib import Path
import json
r=Path.home()/'vb/talk-live-v3/m3ed'
args=json.loads((r/'command.json').read_text())
print([a for a in args if a.startswith('--')])
for f in (r/'late').rglob('frontends.py'):
 print(f)
 s=f.read_text()
 for key in ['def compute_tracks','def install_queries']:
  start=s.find(key);print(s[start:start+(3100 if 'compute' in key else 560)])
