from pathlib import Path
import json
root=Path('/srv/mlteam/workspace')
for name in ['m3ed','dataset_scout','rosario_v1','VIO-Benchmark']:
 print(name,[x.name for x in (root/name).iterdir()][:15])
r=Path.home()/'vb'
for ds in ['m3ed','rosario','winter','summer','garden','park']:
 p=r/('talk-live-v3' if ds=='m3ed' else 'talk-live-v2')/ds
 args=json.loads((p/'command.json').read_text())
 print(ds,args[args.index('--asl')+1],args[args.index('--calib')+1] if '--calib' in args else '')
