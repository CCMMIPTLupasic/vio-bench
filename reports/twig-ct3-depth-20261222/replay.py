import os,subprocess,sys
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
for task in ('residual','contrast','attribution','experiment','replace','threshold','select_control'):
    subprocess.run([sys.executable,'-Werror',task+'.py'],check=True,env=env)
subprocess.run([sys.executable,'-m','pytest','-q','check.py'],check=True,env=env)
subprocess.run([sys.executable,'report.py'],check=True,env=env)
