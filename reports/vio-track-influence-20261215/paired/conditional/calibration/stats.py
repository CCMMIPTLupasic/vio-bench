from pathlib import Path
import json,time,shutil
r=Path.home()/'vb/twig-calibration-20261216'
print('MiB',shutil.disk_usage(r).free//2**20)
for p in r.glob('m3ed*'):
 if not (p/'ready').exists():print(p.name,(p/'stage.log').read_text()[-90:].strip())
for x in [*r.glob('lidar*.log'),*r.glob('probe*.log'),*r.glob('rgb*.log'),*r.glob('teso*.log')]:
 if not (r/x.stem/'summary.json').exists():print(x.name,[s for s in x.read_text().splitlines() if 'clearml' not in s.lower()][-1:])
for x in sorted(r.glob('c*/runner.log'),key=lambda p:p.stat().st_mtime)[-8:]:
 rows=[];jobs=len(json.loads((x.parent/'jobs.json').read_text()))
 for p in x.parent.glob('*/state.json'):
  v=json.loads(p.read_text());rows.append(v['variant'][6:]+'='+str(round(v['APE'],2) if v['status']=='done' else v['status']))
  if v['status']=='failed':print((p.parent/'log').read_text()[-280:] if (p.parent/'log').exists() else v.get('error'))
  if v['status']=='running' and (p.parent/'log').exists():print((p.parent/'log').read_text()[-75:])
 if rows:print(x.parent.name,len(rows),jobs,*rows)
 elif x.stat().st_size>0:print(x.read_text()[-150:])
