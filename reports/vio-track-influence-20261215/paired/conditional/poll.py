import time
from pathlib import Path
r=Path.home()/'vb/twig-ablation-20261215'
for p in r.glob('[cd]*/runner.log'):
 if p.read_text().endswith('finished\n'):continue
 print(p.parent.name,p.read_text()[-160:])
 for q in p.parent.glob('*/log'):
  if (q.parent/'state.json').exists() and '"running"' in (q.parent/'state.json').read_text():
   print(q.parent.name,q.read_text()[-350:])
