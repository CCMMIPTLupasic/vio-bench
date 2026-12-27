from pathlib import Path
import hashlib,zipfile
r=Path(__file__).resolve().parent
b=r.parent/'twig-ablation-20261219'
s=r.parent/'twig-velocity-20261217'/'observer'
paths=[x for x in r.iterdir() if x.suffix in ('.md','.py','.csv','.pdf','.log')]
paths+=[x for folder in ('runs','stress') for x in (r/folder).iterdir() if x.suffix in ('.npz','.csv')]
i=r.parent/'twig-imu-20261220'
paths+=list((i/'inputs').glob('*.npz'))+[i/'packets.csv']
paths+=[b/x for x in ('experiment.py','matching.py','plan.py','audit.py')]
paths+=[x for x in s.rglob('*') if x.is_file() and ('__pycache__' not in x.parts) and ('tools' in x.parts or x.suffix in ('.json','.csv') or x.name=='walkthrough.py')]
target=r/'TWIG-scale-sources.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 hashes=[]
 for x in sorted(paths):
  f=str(x.relative_to(r.parent))
  hashes.append(hashlib.sha256(x.read_bytes()).hexdigest()+'  '+f)
  z.write(x,f)
 z.writestr('SHA256SUMS','\n'.join(hashes)+'\n')
with zipfile.ZipFile(target) as z:
 assert z.testzip() is None
 for name in z.namelist():
  if name.endswith('.py'):compile(z.read(name),name,'exec')
 print(len(z.namelist()),'files',target.stat().st_size)
