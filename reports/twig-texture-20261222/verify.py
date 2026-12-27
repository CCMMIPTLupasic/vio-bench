import csv,zipfile,tempfile,sys,subprocess
from pathlib import Path
def read(n):
    return list(csv.DictReader(open(n+'.csv')))
rows=read('explain')
assert len(rows)==193 and sum(float(r['mix'])>=.3 for r in rows)==177
assert sum(r['flip']=='True' for r in rows)==49
assert sum(int(r['N'])for r in read('gap')if r['group']=='all' and r['mode']=='all')==362975
files=[p for pat in ('inputs/*','*.csv','*.py','*.md','*.txt','*.pdf','*.png','*.npz')for p in Path('.').glob(pat)if p.name!='verify.py']
with zipfile.ZipFile('TWIG-window.zip','w',zipfile.ZIP_DEFLATED)as bundle:
    for p in files:bundle.write(p)
with tempfile.TemporaryDirectory()as d:
    with zipfile.ZipFile('TWIG-window.zip')as bundle:bundle.extractall(d)
    for name in ['grove','explain','permutation','transfer','forest_pairs','show']:
        subprocess.run([sys.executable,name+'.py'],cwd=d,check=True)
    for p in Path('.').glob('*.csv'):assert p.read_bytes()==(Path(d)/p).read_bytes(),p
print('OK')
