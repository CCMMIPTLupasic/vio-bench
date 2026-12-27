"""Reproduce the angular split and one paired replay, or the entire study."""
import sys,os,subprocess,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
d=Path(__file__).resolve().parent
os.chdir(d)
os.environ.update(PYTHONPATH=os.pathsep.join(map(str,[d,d.parent,d.parent.parent])),
                  OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
manifest=d.parent.parent/'SHA256SUMS'
if manifest.exists():
    for line in manifest.read_text().splitlines():
        key,name=line.split('  ',1)
        if name.endswith(('.npz','.py')):assert hashlib.sha256((manifest.parent/name).read_bytes()).hexdigest()==key
def run(*args):
    subprocess.run([sys.executable,*args],check=True)
def route(n):
    for mode in ['main','wide']:run('trajectory.py',n,mode)
    run('protected.py',n)
    if n in ['winter','summer','park','garden']:run('transfer.py',n)
    if n in ['winter','summer']:run('isolate.py',n)
if __name__=='__main__':
    run('smoke.py')
    run('validate_shapes.py')
    if '--full' in sys.argv:
        with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(route,'garden park rosario m3ed winter summer'.split()))
    run('summary.py')
    run('report.py')
    run('audit.py')
