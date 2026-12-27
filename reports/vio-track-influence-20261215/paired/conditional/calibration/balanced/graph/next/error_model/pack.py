from pathlib import Path
import tempfile, subprocess, sys, os, hashlib, zipfile
base=Path.cwd()
files=[p for p in base.glob('*') if p.suffix in ('.csv','.svg','.pdf','.md','.npz','.py','.patch') and p.name not in ('build_patch.py','pack.py')]
files.extend([base/'tests.log',base/'tools/native_joint/ONLINE.md'])
files.extend((base/'tools').rglob('*.py'))
for name in ['score.py','analyze_run.py','full.py','run_stream.py','style.py','scores.csv']:
    files.append(base.parent/name)
for pat in ['records/*.npz','*-main-*.npz','*-wide-*.npz']:
    files.extend(base.parent.glob(pat))
archive='twig-turn-error-sources.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    sums=[]
    for f in files:
        name=str(f.relative_to(base.parent))
        data=f.read_bytes();z.writestr(name,data)
        sums.append(hashlib.sha256(data).hexdigest()+'  '+name+'\n')
    z.writestr('SHA256SUMS',''.join(sums))
with tempfile.TemporaryDirectory() as td:
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        z.extractall(td)
    with open('archive.log','w') as f:
        subprocess.run([sys.executable,'verify.py'],cwd=Path(td)/'error_model',check=True,env={**os.environ,'PYTHONPATH':''},stdout=f,stderr=subprocess.STDOUT)
