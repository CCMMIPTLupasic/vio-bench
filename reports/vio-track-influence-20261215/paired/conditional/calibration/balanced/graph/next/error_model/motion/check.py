"""Reproduce the v*omega experiment from the extracted directory."""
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
        if name.endswith(('.npz','.py')) and 'motion/' not in name:
            assert hashlib.sha256((manifest.parent/name).read_bytes()).hexdigest()==key
def run(*args):
    subprocess.run([sys.executable,*args],check=True)
def route(n):
    run('replay.py',n)
    run('guard.py',n)
if __name__=='__main__':
    if '--full' in sys.argv:
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(route,'garden park rosario m3ed winter summer'.split()))
        run('sensitivity.py')
        for v in ['main','wide']:run('isolate.py',v)
    else:
        run('smoke.py')
    for f in ('diagnose','local','audit','report'):run(f+'.py')
