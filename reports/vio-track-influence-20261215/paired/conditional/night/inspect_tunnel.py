from pathlib import Path
import json
r=Path.home()/'vb'
d=r/'tracked-depth-bench-20261116/runs/prepared/m3ed'
print([k.name for k in d.iterdir()])
m=json.loads((d/'depth-manifest.json').read_text())
print(m.keys(),m['frames'][0],len(m['frames']),m['source'].keys(),str(m.get('calibration_and_index'))[:500])
print((d/'mav0/cam0/data.csv').read_text()[:145])
print([k.name for k in (d/'mav0').iterdir()])
p=r/'talk-live-v3/m3ed'
plan=json.loads((p/'plan.json').read_text())
print(plan['cases'][0]['config'])
for t in (p/'late').glob('*.py'):
 for i,l in enumerate(t.read_text().splitlines()):
  if any(k in l for k in ('4.08','start_time','start-time','start_index','start_frame','gyro_time')):print(t.name,i,l[:145])
