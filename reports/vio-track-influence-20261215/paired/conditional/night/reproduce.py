"""Rebuild from the current directory or a fresh extraction. No network or GPU."""
from pathlib import Path
import os,subprocess,sys
d=Path(__file__).absolute().parent
os.chdir(d)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',MPLBACKEND='Agg')
targets=['-m pytest -q test_local.py','audit.py runs.zip --all','overview.py runs.zip','curves.py runs.zip','labels.py','likelihood.py','predict.py','ray_stats.py','raycheck.py','check_imu.py','transfer.py sand ponds','detrend.py sand ponds','direction.py sand ponds','directions_control.py','replay.py runs.zip','triangulate.py sand ponds','offset.py','diagnosis.py runs.zip','attitude.py runs.zip','gravity_eval.py runs.zip']
if '--resimulate' in sys.argv:targets+=['perturb.py']
for job in targets+['effects_local.py','note.py']:
    print(job,flush=True)
    subprocess.run([sys.executable,*job.split()],check=True)
