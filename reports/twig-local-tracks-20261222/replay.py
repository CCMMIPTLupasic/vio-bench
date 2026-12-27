"""Recompute all metrics and figures offline from saved tracks, with at most two CPU workers."""
from pathlib import Path
import os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def run(task):
    cwd=root/'validate' if task.startswith('validate/') else root
    path=root/Path(task).name
    subprocess.run([sys.executable,str(path)],check=True,env=env,cwd=cwd)
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2)as pool:
        list(pool.map(run,['local.py','validate/local.py']))
        list(pool.map(run,['controls.py','nav.py','globalref.py','validate/holdout.py','age_control.py','validate/age_control.py','measure.py','transfer.py','contrast.py','residual.py']))
    subprocess.run([sys.executable,'-m','pytest','-q','check.py'],cwd=root,env=env,check=True)
    run('report.py')
