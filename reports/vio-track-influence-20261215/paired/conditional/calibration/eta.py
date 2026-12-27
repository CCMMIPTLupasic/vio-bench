from pathlib import Path
import time,os,json,shutil
r=Path.home()/'vb/twig-calibration-20261216'
start=time.time()
print('MiB',shutil.disk_usage(r).free//2**20, 'seconds remaining',round(float((r/'deadline').read_text())-start))
for i in [20,17,18,19,21,22,23,24,25,26,27,28,29,30,31,32,33,34]:
 x=r/f'c{i}'
 jobs=json.loads((x/'jobs.json').read_text())
 ds=jobs[0][0];states=[json.loads(p.read_text()) for p in x.glob('*/state.json')]
 v=[v['started'] for v in states]
 done=(x/'runner.log').read_text().endswith('finished\n')
 print(i,ds,len(v),len(jobs),round((max(v)-min(v))/(len(v)-1),1) if len(v)>1 else None,done)
