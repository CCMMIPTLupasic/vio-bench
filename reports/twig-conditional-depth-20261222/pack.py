from batch import splits
import zipfile
from pathlib import Path
paths=[]
for pat in ['*.py','*.txt','*.md','*.csv','tools/**/*.py','first/*.json','TWIG-conditional.pdf']:
    paths.extend(Path().glob(pat))
for s in splits:
    for pat in ['*.csv','clips.txt','inputs/*.npz']:
        paths.extend(Path(s).glob(pat))
with zipfile.ZipFile('TWIG-conditional.zip','w',zipfile.ZIP_DEFLATED)as z:
    for f in sorted(paths):z.write(f)
with zipfile.ZipFile('TWIG-conditional.zip')as z:
    assert z.testzip() is None
    assert len([n for n in z.namelist() if n.endswith('.npz')])==30
