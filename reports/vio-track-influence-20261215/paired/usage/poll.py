from pathlib import Path
import json,time
r=Path.home()/'vb/twig-ablation-20261215'
for d in sorted(r.glob('u*/runner.log')):
 print(d.parent.name,'ended' if d.read_text().endswith('finished\n') else 'pending')
 for p in sorted(d.parent.glob('*/state.json')):
  v=json.loads(p.read_text());print(v['name'],v.get('status'),v.get('APE','-'),round(v.get('wall_s',time.time()-v['started'])))
  if v.get('status')=='failed':print((p.parent/'log').read_text()[-900:])
