from pathlib import Path
import time,os,json,shutil
r=Path.home()/'vb/twig-calibration-20261216'
print(round(shutil.disk_usage(r).free/2**20),'free MiB')
for p in sorted(r.glob('*/stage.log'))+sorted(r.glob('*.log')):
 print(p.relative_to(r),p.read_text()[-210:])
print([(a.name,[f.name for f in a.glob('*gt*')]) for a in Path('/srv/mlteam/workspace/m3ed').glob('*')][:10])
for x in r.glob('c*/runner.log'):
 print(x.parent.name,x.read_text()[-160:])
