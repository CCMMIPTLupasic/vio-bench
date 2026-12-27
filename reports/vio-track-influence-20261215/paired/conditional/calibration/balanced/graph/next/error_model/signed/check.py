"""Reproduce the signed model experiment in the extracted directory."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,subprocess,hashlib
d=Path(__file__).resolve().parent
os.chdir(d)
os.environ.update(PYTHONPATH=os.pathsep.join(map(str,[d,d.parent,d.parent.parent])),
                  OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
manifest=d.parent.parent/'SHA256SUMS'
if manifest.exists():
    for line in manifest.read_text().splitlines():
        key,name=line.split('  ',1)
        if name.endswith(('.npz','.py')) and 'signed/' not in name:
            assert hashlib.sha256((manifest.parent/name).read_bytes()).hexdigest()==key
def run(*args):
    subprocess.run([sys.executable,*args],check=True)
if __name__=='__main__':
    run('validate_shapes.py')
    run('physics.py')
    if '--full' in sys.argv:
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(lambda n:run('experiment.py',n),'garden park rosario m3ed winter summer'.split()))
            list(pool.map(lambda n:run('clocks.py',n),['park','garden']))
    else:
        run('smoke.py')
    run('audit.py')
    run('report.py')
