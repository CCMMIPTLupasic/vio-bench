"""Reproducible CPU analysis inputs, audit, GPU protocol and raw receipts."""
from pathlib import Path
import numpy as np
import zipfile,json,io,hashlib
d=Path(__file__).parent.resolve()
repo=d.parents[2]/'vio-track-influence'
r=d.parents[1]
src=r/'vio-gpu-session-20261211'
cases=['m3ed','winter','summer','park','garden','rosario']
target=d/'twig-track-sources.zip'
prefix='reports/vio-track-influence-20261215/paired/'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
 for name in ['README.md','twig-track-study.pdf','trajectory.csv','trajectory.json','measurements.zip','combined.json','stress.csv','skips.json','ranking.json','ranking.csv','m3ed-revision-error.csv','revisions.zip','m3ed.zip','winter-frame.png','winter.json','winter-plot.npz','cpu.json','summary_cpu.py','report.py','winter.py','recompute.py','stress_design.json','verification.json']:
  z.write(d/name,prefix+name)
 for path in d.glob('*.svg'):z.write(path,prefix+path.name)
 for k,f in [('r2','jobs-r2.zip'),('r3','jobs.zip'),('r4','stress.zip'),('r5','places.zip'),('r6','retry.zip')]:
  with zipfile.ZipFile(d/f) as pack:
   for name in pack.namelist():
    if name.endswith(('.json','.py')):z.writestr('gpu/'+k+'/'+name,pack.read(name))
 for name in ['right.py','fetch.py','fetch_m3ed.py','download.py']:
  z.write(d/name,'gpu/'+name)
 z.write(d/'README.md','README.md')
 for file in (repo/'tools/track_influence').glob('*.py'):
  z.write(file,str(file.relative_to(repo)))
 for key in ['short_window','motion_groups','paired_depth','revisions','__init__']:
  fn='tools/native_joint/'+key+'.py'
  z.write(repo/fn,fn)
 for case in cases:
  for f in (src/'inputs'/case).glob('*.npz'):z.write(f,'reports/'+str(f.relative_to(r)))
  ref=src/'snapshot-final/references'/case
  for f in [ref/'intrinsics.yaml',ref/'lever.yaml',ref/'reference/gt.txt',ref/'gt_tum.txt']:
   if f.exists():z.write(f,'reports/'+str(f.relative_to(r)))
  with np.load(r/('vio-window-study-20261212/'+case+'.npz')) as file:
   b=io.BytesIO();np.savez(b,gt=file['gt'],lever=file['lever'])
   z.writestr('reports/vio-window-study-20261212/'+case+'.npz',b.getvalue())
 z.writestr('requirements.txt','numpy\nscipy\nopencv-python-headless\npyyaml\nmatplotlib\npytest\n')
print(target,target.stat().st_size)
with zipfile.ZipFile(target) as z:assert z.testzip() is None
(d/'SHA256SUMS').write_text(''.join(hashlib.sha256((d/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in ['twig-track-sources.zip','twig-track-study.pdf','scout-replay.zip','trajectory.json']))
