from pathlib import Path
import json,time
r=Path.home()/'vb/twig-spatial-20261216'
for attempt in range(90):
 if (r/'n46/runner.log').read_text().endswith('finished\n'):break
 time.sleep(2)
q=sorted(r.glob('n[0-9]*/runner.log'))
print(len(q),'batches')
failed=[]
for k in q:
 jobs=json.loads((k.parent/'jobs.json').read_text())
 for ds,mode in jobs:
  p=k.parent/(ds+'-'+mode)/'state.json'
  if not p.exists() or json.loads(p.read_text())['status']!='done':failed.append(k.parent.name+'/'+ds+'-'+mode)
print('missing or unfinished',failed)
