from pathlib import Path
import time,os,json
r=Path.home()/'vb/twig-ablation-20261215'
s=r/'geometry-right'
print('stereo',[(ds,len(list((Path((s/'ramdir').read_text())/ds/'data').glob('*.png'))),(s/(ds+'.ready')).exists()) for ds in ('winter','summer')])
print((s/'right.log').read_text()[-108:])
for d in sorted(r.glob('g[0-9]*/runner.log')):
 print(d.parent.name,'ended' if d.read_text().endswith('finished\n') else 'pending')
 for p in sorted(d.parent.glob('*/state.json')):
  v=json.loads(p.read_text());print(v['name'],v.get('status'),v.get('APE','-'),v.get('fps','-'),round(v.get('wall_s',time.time()-v['started'])))
  if v.get('status')=='failed':print((p.parent/'log').read_text()[-1250:])
print('seconds left',round(float((r/'deadline').read_text())-time.time()))
