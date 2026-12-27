from pathlib import Path
import time,json
r=Path.home()/'vb/twig-ablation-20261215'
s=r/'phase-right'
print('summer',len(list((Path((s/'ramdir').read_text())/'summer'/'data').glob('*.png'))),(s/'summer.ready').exists(),'minutes left',int((float((r/'deadline').read_text())-time.time())/60))
for d in sorted(r.glob('[cd]*/runner.log')):
 if d.parent.name in ('c1','c2'):continue
 print(d.parent.name,'ended' if d.read_text().endswith('finished\n') else 'pending',end=' ')
 for p in sorted(d.parent.glob('*/state.json')):
  v=json.loads(p.read_text())
  print(v['name'],v.get('status'),round(v.get('APE',0),5),round(v.get('fps',0),2),round(v.get('wall_s',time.time()-v['started'])),end=' ')
  if v.get('status')=='failed':print((p.parent/'log').read_text()[-1250:])
 print()
