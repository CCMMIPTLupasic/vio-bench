from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import io,zipfile
cpu=d/'cpu'
with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as z:
 assert set(z.namelist())=={'common_shift_check.py','accel_controls.py'}
 z.extractall(cpu)
env.update(OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(cpu))
for name in ['accel_controls','common_shift_check']:
 p=subprocess.Popen(['nice','-n','16','timeout','-k','5',str(int(1797546200-time.time())),str(py),name+'.py'],cwd=cpu,env=env,stdin=subprocess.DEVNULL,stdout=(cpu/(name+'.log')).open('x'),stderr=subprocess.STDOUT,start_new_session=True)
 print(name,p.pid)
print((d/'extra/extra.log').read_text()[-290:])

