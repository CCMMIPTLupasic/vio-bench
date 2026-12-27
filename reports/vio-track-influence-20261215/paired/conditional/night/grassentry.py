from pathlib import Path
import json
r=Path.home()/'vb'
d=r/'talk-live-v2'/'rosario'
p=d/'fast'
print((r/'joint-revision-cross-20261212/configs/rosario.json').read_text()[:1500])
print((p/'entry.py').read_text()[:1100])
print([v.name for v in p.glob('*')][:29])
for k in (p/'shared.py').read_text().splitlines():
 if any(j in k for j in ('depth_', 'rgbd.', 'RGBD','sensor.yaml','a.asl','calib','cam0','data.csv','intrinsics=')):print(k[:172])
print('baseline',[(p.name,p.stat().st_size) for p in (r/'tracked-depth-bench-20261116/runs/prepared/rosario').iterdir()])
