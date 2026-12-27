from pathlib import Path
import time,os,json
r=Path.home()/'vb/twig-ablation-20261215'
print('left',int(float((r/'deadline').read_text())-time.time()),'right:',(r/'right.log').read_text().splitlines()[-1:])
for d in sorted(r.glob('r*/runner.log')):
 print(d.parent.name,end=' ')
 for p in sorted(d.parent.glob('*/state.json')):
  v=json.loads(p.read_text())
  print(v['name'],round(v['APE'],4) if 'APE' in v else v['status'],end='  ')
  if v.get('status')=='failed' and (p.parent/'log').exists():print((p.parent/'log').read_text()[-650:])
 print()
 if not d.read_text().endswith('finished\n'):print(d.read_text()[-230:])
from pathlib import Path
import json
r=Path.home()/'vb/joint-revision-cross-20261212/configs/park.json'
print({k:v if len(str(v))<100 else '...' for k,v in json.loads(r.read_text()).items()})
