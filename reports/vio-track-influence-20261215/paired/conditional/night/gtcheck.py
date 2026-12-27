from pathlib import Path
import numpy as np
p=Path('/srv/mlteam/workspace/VIO-Benchmark/datasets/sequences')
for root in ['ROOAD/prepared','ROVER/prepared','prepared']:
 for name in sorted((p/root).iterdir()):
  if name.is_dir():
   for f in (name/'evaluation').glob('*.tum'):
    a=np.loadtxt(f)
    print(f.parent.parent.name,a.shape,a[0],np.round(np.std(a[:,4:],0),5))
   if name.name=='Grass01': print((name/'mav0/cam0/data.csv').read_text()[:130],(name/'manifest.json').read_text()[:1200])
