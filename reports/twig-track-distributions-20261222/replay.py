import os,subprocess,sys
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
for job in ('distribution.py','sensitivity.py','fit.py','within.py','trajectory.py','-m pytest -q check.py','report.py'):
    subprocess.run([sys.executable,*job.split()],check=True,env=env)
