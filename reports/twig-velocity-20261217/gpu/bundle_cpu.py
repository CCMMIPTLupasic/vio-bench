from pathlib import Path
import os,json,zipfile
d=Path(os.environ['DAY'])
with zipfile.ZipFile('cpu.zip','w') as z:
 for src in [*d.glob('*.py'),*d.glob('*.cpp'),*d.glob('*.freeze'),*(d/'support').glob('*.py'),Path('remote_cases.py')]:
    z.write(src,src.name)
 for src in (d.parent/'tools').rglob('*.py'):z.write(src,src.relative_to(d.parent))
 for src in (d/'support/records').glob('*.npz'):z.write(src,'records/'+src.name)
 z.writestr('finished.json',json.dumps({k:[f.name for f in (d/k).glob('*.csv')] for k in ('observer','observer-start','coherent')}))
