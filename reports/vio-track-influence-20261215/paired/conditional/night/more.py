from pathlib import Path
from zipfile import ZipFile
root=Path('/srv/mlteam/workspace')
for name in ['m3ed/car_forest_tree_tunnel','VIO-Benchmark/datasets','rosario_v1/sequence_03']:
 print(name,[x.name for x in (root/name).iterdir()][:16])
for f in (root/'dataset_scout').glob('*.zip'):
 with ZipFile(f) as z:print(f.name,[k for k in z.namelist() if k.endswith(('.bag','.db3','.yaml','.mcap','.csv'))][:8])
r=Path.home()/'vb'
for ds in ['m3ed','rosario','winter','summer','garden','park']:
 import json
 p=r/('talk-live-v3' if ds=='m3ed' else 'talk-live-v2')/ds
 args=json.loads((p/'command.json').read_text())
 root=Path(args[args.index('--asl')+1])
 print(ds,len((root/'mav0/cam0/data.csv').read_text().splitlines()),[f.name for f in root.iterdir() if f.name.endswith('.yaml')][:3])
