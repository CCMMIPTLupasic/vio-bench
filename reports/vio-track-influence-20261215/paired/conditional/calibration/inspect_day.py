from pathlib import Path
import json,time,shutil
r=Path.home()/'vb/twig-calibration-20261216'
print('MiB',shutil.disk_usage(r).free//2**20)
for p in r.glob('m3ed*'):print(p.name,(p/'stage.log').read_text()[-65:].strip())
for x in r.glob('lidar*.log'):
 print(x.name,('done' if (r/x.stem/'summary.json').exists() else x.read_text()[-130:]))
for x in sorted(r.glob('c*/runner.log')):
 a=[]
 for p in x.parent.glob('*/state.json'):
  v=json.loads(p.read_text());a.append((v['variant'],v['status'],round(v.get('APE',0),3),round(v.get('fps',0),2)))
  if v['status']=='failed':print((p.parent/'log').read_text()[-720:] if (p.parent/'log').exists() else v.get('error'))
  if v['status']=='running' and (p.parent/'log').exists():print((p.parent/'log').read_text()[-170:])
 print(x.parent.name,a or x.read_text()[-160:])
