from pathlib import Path
from zipfile import ZipFile
root=Path('/srv/mlteam/workspace')
for name in ['ROOAD','ROVER','M3DGR','sequences']:
 r=root/'VIO-Benchmark/datasets'/name
 print(name, [(x.name,'dir' if x.is_dir() else x.stat().st_size//10**6) for x in r.iterdir()][:12])
for f in (root/'dataset_scout').glob('*.zip'):
 with ZipFile(f) as z:
  m=z.read(next(k for k in z.namelist() if k.endswith('metadata.yaml'))).decode()
  print(f.name,[l.strip() for l in m.splitlines() if 'name:' in l][:23])
