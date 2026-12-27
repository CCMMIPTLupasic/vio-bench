from batch import splits
import zipfile
from pathlib import Path
paths=[]
for pat in ['*.py','requirements.txt','*.md','*.csv','tools/**/*.py','first/scale.txt','TWIG-temporal.pdf']:
    paths.extend(Path().glob(pat))
with zipfile.ZipFile('TWIG-temporal.zip','w',zipfile.ZIP_DEFLATED)as z:
    for s in splits+['fresh','fresh2']:
        for pat in ['*.csv','clips.txt','inputs/*.npz','repeat/*.npz']:
            paths.extend(Path(s).glob(pat))
    for f in sorted(paths):
        if f.name!='conditional.py':z.write(f)
with zipfile.ZipFile('TWIG-temporal.zip')as z:
    assert z.testzip() is None
    assert len([n for n in z.namelist() if n.endswith('.npz')])==74
