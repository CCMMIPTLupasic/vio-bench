from pathlib import Path
import json
r=Path.home()/'vb'
d=r/'talk-live-v3'/'m3ed'
a=json.loads((d/'command.json').read_text())
b=json.loads((Path(a[a.index('--asl')+1])/'depth-manifest.json').read_text())
print({k:v for k,v in b['source'].items() if len(str(v))<220})
print('zmax',a[a.index('--z-max')+1],a[a.index('--asl')+1])
