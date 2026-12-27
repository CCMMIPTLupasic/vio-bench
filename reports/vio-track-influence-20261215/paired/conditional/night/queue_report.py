from pathlib import Path
import json,time,shutil
r=Path.home()/'vb/twig-spatial-20261216'
for d in sorted(r.glob('n[0-9]*/runner.log'),key=lambda f:int(f.parent.name[1:])):
 v=[json.loads(x.read_text()) for x in d.parent.glob('*/state.json')]
 jobs=json.loads((d.parent/'jobs.json').read_text())
 print(d.parent.name,sum(x['status']=='done' for x in v),len(jobs),[x['name'] for x in v if x['status']!='done'],round(sum(x.get('wall_s',0) for x in v)))
