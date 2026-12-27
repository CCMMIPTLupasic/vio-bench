from pathlib import Path
import json
r=Path.home()/'vb/twig-ablation-20261215'
for d in sorted(r.glob('r[456789]*/runner.log')):
 print(d.parent.name,'ended' if d.read_text().endswith('finished\n') else 'pending')
 for p in sorted(d.parent.glob('*/state.json')):
  v=json.loads(p.read_text());print(v['name'],v.get('status'),v.get('APE','-'),v.get('injection',{}).get('sha256','')[:10])
  if v.get('status')=='failed' and (p.parent/'log').exists():print((p.parent/'log').read_text()[-600:])
