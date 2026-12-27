from pathlib import Path
import subprocess,sys,os
r=Path.home()/'vb/twig-gyrogroup-20261216/geometry-right'
r.mkdir()
(r/'right.py').write_bytes(sys.stdin.buffer.read())
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
p=subprocess.Popen([str(Path.home()/'mamba/envs/leap/bin/python'),'-u','right.py'],cwd=r,env=env,stdout=(r/'right.log').open('w'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(p.pid)
