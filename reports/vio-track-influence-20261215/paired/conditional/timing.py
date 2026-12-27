from pathlib import Path
import time,json
r=Path.home()/'vb/twig-ablation-20261215'
print(time.time())
for d in sorted(r.glob('[cd]*/runner.log')):
 print(d.parent.name, [int(json.loads(p.read_text())['started']) for p in d.parent.glob('*/state.json')])
