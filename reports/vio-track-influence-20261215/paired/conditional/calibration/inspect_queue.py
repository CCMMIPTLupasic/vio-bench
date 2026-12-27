from pathlib import Path
import time,os,json
r=Path.home()/'vb/twig-calibration-20261216'
for q in sorted(r.glob('c*/runner.log')):
 print(q.parent.name,round(time.time()-q.stat().st_mtime), q.read_text()[-125:])
for f in r.glob('probe*.log'):print(f.name,[s[:100] for s in f.read_text().splitlines() if 'clearml' not in s.lower()][-2:])
