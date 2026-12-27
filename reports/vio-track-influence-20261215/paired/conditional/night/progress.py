from pathlib import Path
import json,time,shutil
r=Path.home()/'vb/twig-spatial-20261216'
for d in sorted(r.glob('n[0-9]*/runner.log'),key=lambda f:int(f.parent.name[1:])):
 allstate=sorted(d.parent.glob('*/state.json'))
 complete=d.read_text().endswith('finished\n')
 print(d.parent.name,'ended' if complete else 'pending',len(allstate),'of',len(json.loads((d.parent/'jobs.json').read_text())))
 if not allstate and d.stat().st_size: print(d.read_text()[-580:])
 for p in allstate:
  v=json.loads(p.read_text())
  hidden=v['ds'] in ['grass1','grass2','rough']
  if not complete or v['status']!='done' or hidden:print(v['name'],v.get('status'),'held' if hidden else v.get('APE','-'),v.get('fps','-'),round(v.get('wall_s',time.time()-v['started'])))
  if v.get('status')=='failed':print((p.parent/'log').read_text()[-940:])
print('seconds left',round(float((r/'deadline').read_text())-time.time()),'storage',shutil.disk_usage(r).free//2**20)
