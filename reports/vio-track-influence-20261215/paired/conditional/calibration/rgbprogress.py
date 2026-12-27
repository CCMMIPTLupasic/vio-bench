from pathlib import Path
import time,os,json,shutil,statistics
r=Path.home()/'vb/twig-calibration-20261216'
print('MiB',shutil.disk_usage(r).free//2**20)
for n in [21,22,23]:
 x=r/f'c{n}'
 for f in sorted(x.glob('*/state.json')):
  v=json.loads(f.read_text()); vals=[]
  if (f.parent/'offset.txt').exists():
   b=[list(map(float,q.split())) for q in (f.parent/'offset.txt').read_text().splitlines()]
   vals=[round(statistics.median(z),5) for z in zip(*b)]
  print(n,v['variant'][6:],v['status'],round(v.get('APE',0),4),round(v.get('fps',0),2),vals[1:3],vals[5:7])
 if (x/'runner.log').exists():print(n,(x/'runner.log').read_text()[-140:])
