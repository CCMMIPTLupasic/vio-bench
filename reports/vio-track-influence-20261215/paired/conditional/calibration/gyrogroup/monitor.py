from pathlib import Path
import json,time,shutil
r=Path.home()/'vb/twig-gyrogroup-20261216'
for d in sorted(r.glob('n[0-9]*/runner.log'),key=lambda f:int(f.parent.name[1:])):
 v=[json.loads(x.read_text()) for x in d.parent.glob('*/state.json')]
 jobs=json.loads((d.parent/'jobs.json').read_text())
 print(d.parent.name,sum(x['status']=='done' for x in v),len(jobs),[x['name'] for x in v if x['status']!='done'],round(sum(x.get('wall_s',0) for x in v)))
print((r/'geometry-right/right.log').read_text()[-190:])
print('seconds left',round(float((r/'deadline').read_text())-time.time()))
for p in r.glob('n*/**/state.json'):
 a=json.loads(p.read_text());print(a['name'],a.get('APE',a['status']),round(time.time()-a['started']))
