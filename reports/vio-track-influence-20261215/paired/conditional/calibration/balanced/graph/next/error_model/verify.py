"""From the extracted archive: python verify.py [--full]."""
import sys, os, hashlib, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
base=Path(__file__).resolve().parent
os.chdir(base)
os.environ.update(OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONPATH=os.pathsep.join(map(str,[base,base.parent])))
if (base.parent/'SHA256SUMS').exists():
    for line in (base.parent/'SHA256SUMS').read_text().splitlines():
        key,name=line.split('  ',1)
        if name.endswith(('.npz','.py','.patch')):
            assert hashlib.sha256((base.parent/name).read_bytes()).hexdigest()==key,name
def run(*args):
    subprocess.run([sys.executable,*args],check=True)
def check(n):
    run('validate.py',n)
    if '--full' in sys.argv:
        run('klt.py',n)
        run('axis_stream.py',n)
if __name__=='__main__':
    run('-m','pytest','-q','tools/native_joint/test_turn_check.py','tools/native_joint/test_turn_gain.py')
    routes='m3ed winter summer rosario park garden'.split()
    with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(check,routes))
    if '--full' in sys.argv:
        for f in ('angular','response','confirm','stress','axis','count','frozen_turn'):run(f+'.py')
        for n in ('rosario','park'):run('axis_replay.py',n)
        with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(lambda n:run('fault.py',n),[n for n in routes if n!='rosario']))
    run('report.py')
    print('Verified 12 paired replays and rendered PDF.')
