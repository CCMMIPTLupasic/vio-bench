from pathlib import Path
import time,os
r=Path.home()/'vb/twig-calibration-20261216'
for p in Path('/dev/shm').glob('twig-weight-*/offset.txt'):
 try:
  a=p.read_text().splitlines();print(len(a),a[-1],[round(float(s.split()[1]),2) for s in a[::max(1,len(a)//10)]])
 except Exception:pass
