from pathlib import Path
import time,os,json,shutil
r=Path.home()/'vb/twig-spatial-20261216'
for d in sorted(r.glob('n[0-9]*/runner.log')):
 if d.read_text().endswith('finished\n'):continue
 print(d.parent.name,'pending')
 if not list(d.parent.glob('*/state.json')):print(d.read_text()[-430:])
 for p in sorted(d.parent.glob('*/state.json')):
  v=json.loads(p.read_text());print(v['name'],v.get('status'),v.get('APE','-' ) if v['ds'] not in ['grass1','grass2','rough'] else 'held',v.get('fps','-'),round(v.get('wall_s',time.time()-v['started'])))
  if v.get('status')=='failed':print((p.parent/'log').read_text()[-950:])
print('seconds left',round(float((r/'deadline').read_text())-time.time()),'storage',shutil.disk_usage(r).free//2**20)
