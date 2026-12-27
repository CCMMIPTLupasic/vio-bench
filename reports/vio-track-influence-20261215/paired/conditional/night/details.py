from pathlib import Path
import json
r=Path.home()/'vb'
d=r/'talk-live-v2'/'garden'
print(json.loads((d/'command.json').read_text())[2:23])
print((d/'fast/parallel_rgbd.py').read_text()[:1000])
print((r/'joint-revision-cross-20261212/configs/garden.json').read_text()[-440:])
for line in (d/'fast/shared.py').read_text().splitlines():
 if 'geometry=' in line or 'I.get(' in line or 'I[' in line or 'load_sidecar(' in line or 'RGBDSequence' in line:print(line[:130])
for p in (Path('/srv/mlteam/workspace')/'VIO-Benchmark/datasets').glob('*/README.md'):
 print(p, p.read_text()[:230])
