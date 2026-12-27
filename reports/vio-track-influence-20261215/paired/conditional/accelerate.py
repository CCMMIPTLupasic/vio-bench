from pathlib import Path
import subprocess,sys,os
r=Path.home()/'vb/twig-ablation-20261215/phase-right'
assert not (r/'prefetch.py').exists() and (r/'ramdir').exists()
(r/'prefetch.py').write_bytes(sys.stdin.buffer.read())
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
p=subprocess.Popen([str(Path.home()/'mamba/envs/leap/bin/python'),'-u','prefetch.py'],cwd=r,env=env,stdout=(r/'prefetch.log').open('w'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(p.pid)
