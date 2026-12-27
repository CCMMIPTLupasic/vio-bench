from pathlib import Path
import json,time,shutil
r=Path.home()/'vb/twig-calibration-20261216'
for d in sorted(r.glob('c[0-9]*/runner.log'),key=lambda f:int(f.parent.name[1:])):
 allstate=sorted(d.parent.glob('*/state.json'))
 complete=d.read_text().endswith('finished\n')
 jobs=json.loads((d.parent/'jobs.json').read_text())
 if complete and len(allstate)==len(jobs) and all(json.loads(p.read_text())['status']=='done' for p in allstate):continue
 if not d.stat().st_size:continue
 print(d.parent.name,'ended' if complete else 'pending',len(allstate),'of',len(jobs))
 if not allstate or time.time()-d.stat().st_mtime>900:print(d.read_text()[-580:])
 for p in allstate:
  v=json.loads(p.read_text())
  if v['status']=='running':print(v['name'],round(time.time()-v['started']))
  if v.get('status')=='failed':print(v['name'],(p.parent/'log').read_text()[-880:])
print('seconds left',round(float((r/'deadline').read_text())-time.time()),'storage',shutil.disk_usage(r).free//2**20)
