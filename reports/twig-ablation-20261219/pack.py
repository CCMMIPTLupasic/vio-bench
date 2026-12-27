from pathlib import Path
import zipfile,hashlib
r=Path(__file__).resolve().parent
s=r.parent/'twig-velocity-20261217'/'observer'
paths=[p for p in r.rglob('*') if p.is_file() and (p.relative_to(r).parts[0] in ('runs','data') or (p.parent==r and p.suffix in ('.md','.csv','.py','.log','.pdf','.zip') and p.name not in ('TWIG-VIO-ablation-sources.zip','gpu_check.py')))]
paths.extend(p for p in s.rglob('*') if p.is_file() and '__pycache__' not in p.parts and (p.suffix in ('.json','.csv') or p.name=='walkthrough.py' or 'tools' in p.parts))
target=r/'TWIG-VIO-ablation-sources.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 hashes=[]
 for p in sorted(paths):
  name=str(p.relative_to(r.parent))
  hashes.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+name)
  z.write(p,name)
 z.writestr('SHA256SUMS','\n'.join(hashes)+'\n')
with zipfile.ZipFile(target) as z:
 assert z.testzip() is None
 print(len(z.namelist()),target.stat().st_size)
