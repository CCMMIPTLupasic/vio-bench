from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
x=d/'geometry-right'
assert x.is_symlink() and x.resolve()==src.parent/'geometry-right'
x.rename(d/'obsolete-pointer')
x.mkdir()
(x/'right.py').write_bytes(sys.stdin.buffer.read())
p=subprocess.Popen([str(py),'-u','right.py'],cwd=x,env=dict(env,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),stdout=(x/'right.log').open('w'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(p.pid)
print((d/'live/runner.log').read_text()[-480:])
