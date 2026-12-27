from pathlib import Path
import json
r=Path.home()/'vb'
for p in (r/'balanced-20261213/balanced/tools/native_joint').glob('*.py'):
 for i,l in enumerate(p.read_text().splitlines()):
  if any(k in l for k in ('start_time','start-time','start_index','start_frame')):print(p.name,i,l[:145])
d=r/'twig-spatial-20261216/n13'
print((d/'runner.log').read_text()[-530:])
for p in sorted(d.glob('*/log')):print(p.parent.name,p.read_text()[-140:])
