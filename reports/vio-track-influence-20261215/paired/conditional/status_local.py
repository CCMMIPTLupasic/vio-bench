from pathlib import Path
import time
r=Path.home()/'vb/twig-ablation-20261215'
for d in sorted(r.glob('[cd]*/runner.log')):
 print(time.time(),d.parent.name, d.read_text()[-485:], [a.name for a in d.parent.glob('*') if a.is_dir()])
