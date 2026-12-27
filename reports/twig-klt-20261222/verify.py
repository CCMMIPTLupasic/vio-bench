import os,subprocess,sys,tempfile,csv
from pathlib import Path
from zipfile import ZipFile
def rows(f):
    with open(f) as stream:return list(csv.DictReader(stream))
with tempfile.TemporaryDirectory(dir='.') as tmp:
    root=Path(tmp).resolve()
    with ZipFile('TWIG-KLT-replay.zip') as z:z.extractall(root)
    for script in ('fit_klt.py','check.py','evaluate.py','analysis_klt.py'):
        subprocess.run([sys.executable,script],cwd=root,env=dict(os.environ,TWIG_OLD=str(root/'upstream')),check=True)
    ref=rows('scores.csv');out=rows(root/'scores.csv')
    assert len(out)==len(ref)==231
    for a,b in zip(ref,out):
        assert all(a[k]==b[k]for k in ('route','model','seed','start','poses','paired'))
        assert abs(float(a['ape'])-float(b['ape']))<1e-6
print('Verified all 231 APE rows in standalone replay.')
