import os,subprocess,sys
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
for task in [['evaluate.py'],['finish.py'],['-m','pytest','-q','test_gate.py','test_adapter.py'],['report.py']]:
    subprocess.run([sys.executable,*task],check=True,env=env)
