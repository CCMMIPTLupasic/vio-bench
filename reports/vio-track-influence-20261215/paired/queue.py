from pathlib import Path
import json,time
r=Path.home()/'vb/twig-ablation-20261215'
for d in sorted(r.glob('r*/runner.log')):
 print(d.parent.name,'ended' if d.read_text().endswith('finished\n') else 'pending',len(list(d.parent.glob('*/result.json'))))
 for f in d.parent.glob('*/state.json'):
  a=json.loads(f.read_text())
  if a['status']=='running':print(a['name'],int(time.time()-a['started']))
  if a['status']=='failed':print('failed',a['name'],(f.parent/'log').read_text()[-350:])
print((r/'right.log').read_text().splitlines()[-1:])
