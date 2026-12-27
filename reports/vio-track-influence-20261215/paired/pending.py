from pathlib import Path
import time,os
r=Path.home()/'vb/twig-ablation-20261215'
for d in sorted(r.glob('r*/runner.log')):
 print(d.parent.name,int(time.time()-d.stat().st_mtime),d.read_text()[-580:])
 for p in d.parent.glob('*-*/protocol.json'):
  if not (p.parent/'state.json').exists():print(p.parent.name,'missing state')
