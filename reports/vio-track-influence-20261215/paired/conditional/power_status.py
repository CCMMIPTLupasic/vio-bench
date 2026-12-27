from pathlib import Path
import time,os,json
r=Path.home()/'vb/twig-ablation-20261215'
s=r/'power-right'
for ds in ['winter','summer']:
 print(ds,len(list((Path((s/'ramdir').read_text())/ds/'data').glob('*.png'))),(s/(ds+'.ready')).exists())
for d in sorted(r.glob('e[0-9]*/runner.log')):
 print(d.parent.name,'ended' if d.read_text().endswith('finished\n') else 'pending')
 for p in sorted(d.parent.glob('*/state.json')):
  v=json.loads(p.read_text());print(v['name'],v.get('status'),v.get('APE','-'),v.get('fps','-'),round(v.get('wall_s',time.time()-v['started'])))
  if v.get('status')=='failed':print((p.parent/'log').read_text()[-1250:])
print((s/'prefetch.log').read_text()[-100:])
