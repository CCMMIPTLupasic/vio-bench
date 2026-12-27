from pathlib import Path
import json,time,shutil
r=Path.home()/'vb/twig-gyrogroup-20261216'
for p in r.glob('n*/**/state.json'):
 a=json.loads(p.read_text());print(p.parent.parent.name,a['name'],a.get('APE',a['status']),round(a.get('wall_s') or time.time()-a['started']))
 if a['status']=='failed' and p.parent.parent.name not in ['n1','n2']:print((p.parent/'log').read_text()[-950:])
 if a['status']=='running':print((p.parent/'log').read_text()[-100:])
print('seconds left',round(float((r/'deadline').read_text())-time.time()))
