from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
cpu=d/'cpu'
env.update(OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(cpu))
body=sys.stdin.buffer.read()
compile(body,'paired_link.py','exec')
(cpu/'paired_link.py').write_bytes(body)
p=subprocess.Popen(['nice','-n','16','timeout','-k','5',str(int(1797546200-time.time())),str(py),'paired_link.py'],cwd=cpu,env=env,stdin=subprocess.DEVNULL,stdout=(cpu/'paired_link.log').open('x'),stderr=subprocess.STDOUT,start_new_session=True)
print(p.pid)
print((d/'continuity/live/runner.log').read_text()[-300:])
