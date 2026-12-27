from pathlib import Path
import json
r=Path.home()/'vb'
p=r/'talk-live-v3/m3ed/late/online_depth.py'
print(p.read_text()[:5200])
p=r/'talk-live-v3/m3ed/plan.json'
print(list(json.loads(p.read_text())['cases'][0]['extra_env']))
