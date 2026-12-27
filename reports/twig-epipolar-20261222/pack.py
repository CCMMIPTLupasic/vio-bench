import zipfile
from pathlib import Path
from batch import splits
files=[]
for pat in ['*.py','*.txt','*.md','*.html','*.csv','tools/**/*.py','first/scale.txt']:
    files+=list(Path().glob(pat))
for s in splits:
    for pat in ['*.csv','clips.txt','inputs/*.npz']:
        files+=list((Path(s)).glob(pat))
with zipfile.ZipFile('TWIG-epipolar.zip','w',zipfile.ZIP_DEFLATED)as z:
    for f in files:z.write(f)
with zipfile.ZipFile('TWIG-epipolar.zip')as z:assert z.testzip() is None
