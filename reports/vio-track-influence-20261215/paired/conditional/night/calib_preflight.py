from pathlib import Path
import json
r=Path.home()/'vb'
for p in (r/'balanced-20261213/balanced/tools/native_joint').glob('*.py'):
 for i,l in enumerate(p.read_text().splitlines()):
  if any(k in l.lower() for k in ('online_depth','from rgbd_inputs','stereoreader','depth_geometry','m3ed','stereo_input')) and p.name in ('run_online.py','online_runtime.py','prepare_online.py','stereo_input.py'):print(p.name,i,l[:145])
print([p.name for p in (r/'twig-spatial-20261216/n26').iterdir()])
p=r/'talk-live-v3/m3ed/late/online_depth.py'
print(p.read_text()[-500:])
