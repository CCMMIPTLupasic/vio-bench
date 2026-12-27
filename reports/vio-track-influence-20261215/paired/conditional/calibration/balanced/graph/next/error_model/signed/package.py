from pathlib import Path
import tempfile, hashlib, subprocess, zipfile, sys, os
base=Path.cwd()
top=base.parent.parent
files=[p for p in base.glob('*') if p.suffix in ('.csv','.svg','.pdf','.md','.py','.npz') and p.name!='package.py']
for x in ['score.py','full.py','analyze_run.py','run_stream.py','style.py']:files.append(top/x)
for pat in ['records/*.npz','*-main-ray.npz','*-main-combined.npz','*-wide-combined.npz','error_model/tools/**/*.py','error_model/klt-*.csv','error_model/*-checked.npz','error_model/angular.py','error_model/bias_audit.py','error_model/README.md']:
    files.extend(top.glob(pat))
path=base/'twig-turn-physics-sources.zip'
with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
    sums=[]
    for f in files:
        name=str(f.relative_to(top));b=f.read_bytes();z.writestr(name,b)
        sums.append(hashlib.sha256(b).hexdigest()+'  '+name+'\n')
    z.writestr('SHA256SUMS',''.join(sums))
with tempfile.TemporaryDirectory() as td:
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        z.extractall(td)
    with open('test.log','w') as f:
        subprocess.run([sys.executable,'check.py'],cwd=Path(td)/'error_model/signed',env={**os.environ,'PYTHONPATH':''},check=True,stdout=f,stderr=subprocess.STDOUT)
print(len(files),'checked')
