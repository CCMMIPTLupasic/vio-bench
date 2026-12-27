from pathlib import Path
import json,time
r=Path.home()/'vb/twig-ablation-20261215/u2'
for p in sorted(r.glob('*/state.json')):
 v=json.loads(p.read_text());print(v['name'],v.get('status'),v.get('APE','-'),round(v.get('wall_s',time.time()-v['started'])))
 if v.get('status')=='failed':print((p.parent/'log').read_text()[-900:])
 if v.get('status')=='done':print(json.loads((p.parent/'result.json').read_text())['summary'].get('borrow'))
print('ended' if (r/'runner.log').read_text().endswith('finished\n') else 'queued')
