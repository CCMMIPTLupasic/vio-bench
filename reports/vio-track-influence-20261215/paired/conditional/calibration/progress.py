from pathlib import Path
import json,time,shutil
r=Path.home()/'vb/twig-calibration-20261216'
print('MiB',shutil.disk_usage(r).free//2**20)
for p in r.glob('m3ed*'):
 if not (p/'ready').exists():print(p.name,(p/'stage.log').read_text()[-90:].strip())
for x in r.glob('lidar*.log'):
 if not (r/x.stem/'summary.json').exists():print(x.name,x.read_text()[-130:])
for x in sorted(r.glob('c*/runner.log'),key=lambda p:p.stat().st_mtime)[-6:]:
 a=[]
 if x.parent.name=='c1':continue
 for p in x.parent.glob('*/state.json'):
  v=json.loads(p.read_text());a.append((v['variant'],v['status'],round(v.get('APE',0),3),round(v.get('fps',0),2)))
  if v['status']=='failed':print((p.parent/'log').read_text()[-650:] if (p.parent/'log').exists() else v.get('error'))
  if v['status']=='running' and (p.parent/'log').exists():print((p.parent/'log').read_text()[-150:])
 for f in x.parent.glob('*/offset.txt'):
  q=f.read_text().splitlines();print(f.parent.name,len(q),[round(float(z.split()[1]),3) for z in q[::max(1,len(q)//6)]])
 print(x.parent.name,a or x.read_text()[-160:])
