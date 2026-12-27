from pathlib import Path
import time,os
r=Path.home()/'vb/twig-ablation-20261215/phase-right'
print('exists',r.exists(),(r/'right.log').read_text()[-250:])
if (r/'ramdir').exists():
 for case in ('winter','summer'):
  print(case,len(list((Path((r/'ramdir').read_text())/case/'data').glob('*.png'))))
