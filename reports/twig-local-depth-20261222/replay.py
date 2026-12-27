from pathlib import Path
import os,subprocess,sys
env=dict(os.environ,PYTHONPATH='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
for call in ['depth.py','graph_run/local.py','graph_run/joint_check.py','joint_metrics.py','agreement.py','-m pytest -q check.py']:
    subprocess.run([sys.executable,*call.split()],check=True,cwd=Path(__file__).parent.resolve(),env=env)
