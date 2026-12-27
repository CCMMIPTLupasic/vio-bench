from pathlib import Path
import json
r=Path.home()/'vb'
d=r/'talk-live-v2'/'garden'
a=json.loads((d/'command.json').read_text())
b=json.loads((Path(a[a.index('--asl')+1])/'depth-manifest.json').read_text())
print({k:v for k,v in b['source'].items() if len(str(v))<220})
print(b['frames'][0])
print([l.strip() for l in (d/'fast/parallel_rgbd.py').read_text().splitlines() if 'source' in l or 'sgbm' in l][:9])
