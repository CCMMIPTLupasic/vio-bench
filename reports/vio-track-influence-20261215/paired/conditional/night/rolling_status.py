from pathlib import Path
import json,time
root=Path.home()/'vb/twig-spatial-20261216'
for batch in [44,45,46]:
 for f in (root/f'n{batch}').glob('*/state.json'):
  a=json.load(open(f)); print(a['name'],a['status'],a.get('APE','...'),round(a.get('wall_s',time.time()-a['started'])))
