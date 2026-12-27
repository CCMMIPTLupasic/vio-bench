from pathlib import Path
import json,time
r=Path.home()/'vb/twig-ablation-20261215'
print('time left',int(float((r/'deadline').read_text())-time.time()))
print((r/'phase-right/right.log').read_text()[-115:])
for d in sorted(r.glob('[cd]*/runner.log')):
 print(d.parent.name,'ended' if d.read_text().endswith('finished\n') else 'pending')
 for p in sorted(d.parent.glob('*/state.json')):
  v=json.loads(p.read_text());print(v['name'],v.get('status'),v.get('APE','-'),v.get('fps','-'),round(v.get('wall_s',time.time()-v['started'])))
  if v.get('status')!='done' and (p.parent/'log').exists():print((p.parent/'log').read_text()[-1250:])
