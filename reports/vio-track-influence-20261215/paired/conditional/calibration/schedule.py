from pathlib import Path
import json,time,shutil
r=Path.home()/'vb/twig-calibration-20261216'
print('MiB',shutil.disk_usage(r).free//2**20)
for x in sorted(r.glob('c*/runner.log'),key=lambda p:p.stat().st_mtime):
 idx=int(x.parent.name[1:])
 if idx<14:continue
 a=[json.loads(i.read_text()) for i in x.parent.glob('*/state.json')]; rows=[]
 for v in a:
  if v['status']=='running':rows.append(v['variant'][6:]+' '+str(round(time.time()-v['started']))+'s')
  elif v['status']=='failed':rows.append('FAILED '+v['variant'])
  elif v['status']=='done':rows.append(v['variant'][6:]+'='+str(round(v['APE'],2)))
 if rows and (not x.read_text().endswith('finished\n') or time.time()-x.stat().st_mtime<4500 or 'FAILED' in str(rows)):print(idx,len(rows),*rows)
 if not rows and x.stat().st_size>0:print(idx,x.read_text()[-190:])
