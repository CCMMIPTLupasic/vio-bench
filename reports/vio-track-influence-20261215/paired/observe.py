from pathlib import Path
import time,subprocess,json
r=Path.home()/'vb/twig-ablation-20261215'
print('time',time.time(),'left',int(float((r/'deadline').read_text())-time.time()))
print((r/'right.log').read_text()[-90:])
for d in sorted(r.glob('r*/runner.log')):
 print(d.parent.name,d.read_text()[-330:])
 for p in sorted(d.parent.glob('*/state.json')):
  v=json.loads(p.read_text())
  print(v['name'],v.get('status'),v.get('APE','-'),round(v.get('fps',0),2),v.get('error','')[:50])
  if v.get('status')!='done' and (p.parent/'log').exists():print((p.parent/'log').read_text()[-500:])
